/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

namespace dispenso {
namespace detail {

// Implementation note regarding then():
//
// At some point we tried to add Future::then()&&.  The impetus was that we figured we could avoid
// making an extra copy of the *this, avoiding primarily an atomic reference increment and
// decrement.  This lead to a 15% speedup in benchmarks.  The problem was that we were retaining a
// copy of the bare pointer impl_ in order to call addToThenChainOrExecute.  This could lead to a
// case where our impl_ only had one reference going into addToThenChainOrExecute, and internal to
// that, the func is scheduled, which creates a race between the execution and potential cleanup of
// the future internals, against completion of addToThenChainOrExecute.
//
// In reality this leads to *requiring* a bump of the reference count prior to
// addToThenChainOrExecute, and a decrement afterwards.  This isn't at all cheaper (in benchmarks)
// than just making the copy.  The moral of the story?  Don't bother with Future::then()&&.

template <typename Result>
template <typename RetResult, typename F, typename Schedulable>
FutureImplBase<RetResult>* FutureBase<Result>::thenImpl(
    F&& f,
    Schedulable& sched,
    std::launch asyncPolicy,
    std::launch deferredPolicy) {
  Future<Result> copy(*this);
  auto func = [f = std::move(f), copy = std::move(copy)]() mutable -> RetResult {
    copy.wait();
    return f(std::move(copy));
  };

  auto* retImpl = createFutureImpl<RetResult>(
      std::move(func), (deferredPolicy & std::launch::deferred) == std::launch::deferred, nullptr);
  impl_->addToThenChainOrExecute(retImpl, sched, asyncPolicy);
  return retImpl;
}

template <typename Result>
template <typename RetResult, typename F>
FutureImplBase<RetResult>* FutureBase<Result>::thenImpl(
    F&& f,
    TaskSet& sched,
    std::launch asyncPolicy,
    std::launch deferredPolicy) {
  Future<Result> copy(*this);
  auto func = [f = std::move(f), copy = std::move(copy)]() mutable -> RetResult {
    copy.wait();
    return f(std::move(copy));
  };

  // Counted once made: making it moves f, which may throw.
  auto* retImpl = createFutureImpl<RetResult>(
      std::move(func),
      (deferredPolicy & std::launch::deferred) == std::launch::deferred,
      &sched.completionCounter());
  sched.template notePushed<true>(1);
  impl_->addToThenChainOrExecute(retImpl, sched.pool(), asyncPolicy);
  return retImpl;
}

template <typename Result>
template <typename RetResult, typename F>
FutureImplBase<RetResult>* FutureBase<Result>::thenImpl(
    F&& f,
    ConcurrentTaskSet& sched,
    std::launch asyncPolicy,
    std::launch deferredPolicy) {
  Future<Result> copy(*this);
  auto func = [f = std::move(f), copy = std::move(copy)]() mutable -> RetResult {
    copy.wait();
    return f(std::move(copy));
  };

  // Counted once made: making it moves f, which may throw.
  auto* retImpl = createFutureImpl<RetResult>(
      std::move(func),
      (deferredPolicy & std::launch::deferred) == std::launch::deferred,
      &sched.completionCounter());
  sched.template notePushed<false>(1);
  impl_->addToThenChainOrExecute(retImpl, sched.pool(), asyncPolicy);
  return retImpl;
}

template <size_t index, typename... Ts>
struct ForEachApply {
  template <typename F>
  void operator()(std::tuple<Ts...>& t, F f) {
    if (f(std::get<index>(t))) {
      ForEachApply<index - 1, Ts...>{}(t, f);
    }
  }
};

template <typename... Ts>
struct ForEachApply<size_t{0}, Ts...> {
  template <typename F>
  void operator()(std::tuple<Ts...>& t, F f) {
    f(std::get<0>(t));
  }
};

template <typename F, typename... Ts>
void forEach(std::tuple<Ts...>& t, F f) {
  constexpr size_t size = std::tuple_size<std::tuple<Ts...>>::value;
  ForEachApply<size - 1, Ts...>{}(t, f);
}

template <typename VecType>
struct WhenAllSharedVec {
  VecType vec;
  std::atomic<size_t> count;
  OnceFunction f;

  template <typename InputIt, typename T = typename std::iterator_traits<InputIt>::value_type>
  WhenAllSharedVec(InputIt first, InputIt last) : vec(first, last), count(vec.size()) {}
};

template <typename Tuple>
struct WhenAllSharedTuple {
  Tuple tuple;
  std::atomic<size_t> count;
  OnceFunction f;
  template <typename... Types>
  WhenAllSharedTuple(Types&&... args)
      : tuple(std::make_tuple(std::forward<Types>(args)...)),
        count(std::tuple_size<Tuple>::value) {}
};

struct InterceptionInvoker {
  void schedule(OnceFunction f) {
    savedOffFn = std::move(f);
  }
  void schedule(OnceFunction f, ForceQueuingTag) {
    savedOffFn = std::move(f);
  }
  OnceFunction savedOffFn;
};

// Waits for a when_any winner. The inputs' .then callbacks race to claim the winner and signal
// the event; get() on the result waits for that rather than for any one input, so it returns as
// soon as the first input finishes. If no input has started after a short grace (every pool thread
// is busy, perhaps waiting like us), it runs an unstarted input itself so the wait cannot strand. A
// started input need not finish while we wait if the waiting thread is the one running it, as in
// when_any(A, B) waited on inside A, and an unstarted one may be queued behind the waiting thread,
// as on a one-thread pool whose thread waits: a waiter on a pool thread, or running a future, gives
// started inputs a longer grace, then does the same. Otherwise (a thread outside every pool) it
// waits for a started input without a limit (a timed wait costs about 20 us more per call on
// macOS). Once every input has started it always waits without a limit.
//
// One word holds the outcome: the event's status is kNoWinner until the winning input's index is
// stored in it. The claiming callback holds the shared state, so the event outlives its wake.
struct WhenAnyWaiter {
  static constexpr int kNoWinner = -1;
  CompletionEventImpl winner{kNoWinner};

  // when_any's inputs are indexed by int; more than INT_MAX inputs is not supported.
  static bool fits(size_t numInputs) {
    return numInputs <= static_cast<size_t>(std::numeric_limits<int>::max());
  }

  // Returns true if idx is the winner.
  bool claim(size_t idx) {
    int expected = kNoWinner;
    if (winner.intrusiveStatus().compare_exchange_strong(
            expected, static_cast<int>(idx), std::memory_order_acq_rel)) {
      winner.tryNotify();
      return true;
    }
    return false;
  }

  // runOneUnstarted runs one input that has not started, if any, and returns whether it found one.
  template <typename AnyStarted, typename RunOneUnstarted>
  size_t await(AnyStarted anyStarted, RunOneUnstarted runOneUnstarted) {
    constexpr std::chrono::microseconds kGrace{50};
    constexpr std::chrono::milliseconds kStartedGrace{1};
    while (true) {
      const int w = winner.intrusiveStatus().load(std::memory_order_acquire);
      if (w != kNoWinner) {
        return static_cast<size_t>(w);
      }
      if (anyStarted()) {
        // A started input will finish and claim (if nothing beats it), unless this thread is the
        // one running it. This wait runs as the result future's function, which counts as one
        // running future; more means the waiter is inside another future, perhaps an input. A
        // pool thread may also hold up an unstarted input queued on its pool.
        const PerThreadInfo& self = PerPoolPerThreadInfo::current();
        if (self.pool == nullptr && self.runningFutures <= 1) {
          winner.waitUntilChanged(kNoWinner);
          continue;
        }
        if (waitForWinner(kStartedGrace)) {
          continue;
        }
      } else {
        auto deadline = std::chrono::steady_clock::now() + kGrace;
        bool started = false;
        while (std::chrono::steady_clock::now() < deadline) {
          if (winner.intrusiveStatus().load(std::memory_order_acquire) != kNoWinner ||
              anyStarted()) {
            started = true;
            break;
          }
          cpuRelax();
        }
        if (started) {
          continue;
        }
      }
      if (!runOneUnstarted()) {
        // Every input has started: one of them will claim.
        winner.waitUntilChanged(kNoWinner);
      }
    }
  }

 private:
  // Waits up to grace for a winner, through spurious wakes; returns whether there is one.
  bool waitForWinner(std::chrono::microseconds grace) {
    const auto deadline = std::chrono::steady_clock::now() + grace;
    while (true) {
      const auto left = deadline - std::chrono::steady_clock::now();
      if (left <= decltype(left)::zero()) {
        return winner.intrusiveStatus().load(std::memory_order_acquire) != kNoWinner;
      }
      if (winner.waitForChange(kNoWinner, left)) {
        return true;
      }
    }
  }
};

template <typename VecType>
struct WhenAnySharedVec {
  VecType vec;
  WhenAnyWaiter waiter;
  OnceFunction f;

  template <typename InputIt>
  WhenAnySharedVec(InputIt first, InputIt last) : vec(first, last) {
    assert(WhenAnyWaiter::fits(vec.size()));
  }
};

template <typename Tuple>
struct WhenAnySharedTuple {
  Tuple tuple;
  WhenAnyWaiter waiter;
  OnceFunction f;
  template <typename... Types>
  WhenAnySharedTuple(Types&&... args) : tuple(std::make_tuple(std::forward<Types>(args)...)) {}
};

template <typename Invoker, typename... Futures>
auto whenAllTuple(Invoker& invoker, Futures&&... futures)
    -> Future<std::tuple<std::decay_t<Futures>...>> {
  using TupleType = std::tuple<std::decay_t<Futures>...>;
  using ResultFuture = Future<TupleType>;

  // TODO(bbudge): Can write something faster than make_shared using SmallBufferAllocator.
  auto shared =
      std::make_shared<detail::WhenAllSharedTuple<TupleType>>(std::forward<Futures>(futures)...);

  auto whenComplete = [shared]() -> TupleType {
    forEach(shared->tuple, [&shared](auto& future) {
      if (0 == shared->count.load(std::memory_order_acquire)) {
        return false;
      }
      future.wait();
      return true;
    });
    return std::move(shared->tuple);
  };

  ResultFuture res(std::move(whenComplete), invoker);

  shared->f = std::move(invoker.savedOffFn);
  // Avoid sequencing issue by getting the reference prior to the std::move.
  auto& tuple = shared->tuple;
  forEach(tuple, [shared = std::move(shared)](auto& future) {
    future.then(
        [shared](auto&&) {
          if (shared->count.fetch_sub(1, std::memory_order_release) == 1) {
            // Pairs with the other futures' release decrements, as in Future's shared state. f's
            // first act is an acquire load of count that already orders it; this says so here.
            std::atomic_thread_fence(std::memory_order_acquire);
            shared->f();
          }
        },
        kImmediateInvoker);
    return true;
  });

  return res;
}

template <typename Invoker, typename InputIt>
Future<std::vector<typename std::iterator_traits<InputIt>::value_type>>
whenAllIterators(Invoker& invoker, InputIt first, InputIt last) {
  using VecType = std::vector<typename std::iterator_traits<InputIt>::value_type>;
  using ResultFuture = Future<VecType>;

  if (first == last) {
    return make_ready_future(VecType());
  }

  // TODO(bbudge): Can write something faster than make_shared using SmallBufferAllocator.
  auto shared = std::make_shared<detail::WhenAllSharedVec<VecType>>(first, last);

  auto whenComplete = [shared]() -> VecType {
    for (auto& f : shared->vec) {
      if (0 == shared->count.load(std::memory_order_acquire)) {
        break;
      }
      f.wait();
    }
    return std::move(shared->vec);
  };

  ResultFuture res(std::move(whenComplete), invoker);

  shared->f = std::move(invoker.savedOffFn);
  for (auto& s : shared->vec) {
    s.then(
        [shared](auto&&) {
          if (shared->count.fetch_sub(1, std::memory_order_release) == 1) {
            // Pairs with the other futures' release decrements, as in Future's shared state. f's
            // first act is an acquire load of count that already orders it; this says so here.
            std::atomic_thread_fence(std::memory_order_acquire);
            shared->f();
          }
        },
        kImmediateInvoker);
  }

  return res;
}

template <typename Invoker, typename... Futures>
auto whenAnyTuple(Invoker& invoker, Futures&&... futures) -> Future<size_t> {
  using TupleType = std::tuple<std::decay_t<Futures>...>;
  using ResultFuture = Future<size_t>;

  auto shared =
      std::make_shared<detail::WhenAnySharedTuple<TupleType>>(std::forward<Futures>(futures)...);

  // Runs when the winner's .then fires (via shared->f), or inline from get() on the result before
  // any input has finished; see WhenAnyWaiter.
  auto whenComplete = [shared]() -> size_t {
    return shared->waiter.await(
        [&shared]() {
          bool any = false;
          forEach(shared->tuple, [&any](auto& future) {
            any = !FutureAccess::impl(future)->notStarted();
            return !any;
          });
          return any;
        },
        [&shared]() {
          bool found = false;
          forEach(shared->tuple, [&found](auto& future) {
            auto* impl = FutureAccess::impl(future);
            if (impl->notStarted()) {
              found = true;
              impl->tryRunInline();
              return false;
            }
            return true;
          });
          return found;
        });
  };

  ResultFuture res(std::move(whenComplete), invoker);

  shared->f = std::move(invoker.savedOffFn);
  // forEach visits the tuple back to front; indices count down to match.
  size_t idx = std::tuple_size<TupleType>::value;
  auto& tuple = shared->tuple;
  forEach(tuple, [shared, &idx](auto& future) {
    --idx;
    size_t myIdx = idx;
    future.then(
        [shared, myIdx](auto&&) {
          if (shared->waiter.claim(myIdx)) {
            shared->f();
          }
        },
        kImmediateInvoker);
    return true;
  });

  return res;
}

template <typename Invoker, typename InputIt>
Future<size_t> whenAnyIterators(Invoker& invoker, InputIt first, InputIt last) {
  using VecType = std::vector<typename std::iterator_traits<InputIt>::value_type>;
  using ResultFuture = Future<size_t>;

  if (first == last) {
    // Empty range: no winner possible. Return SIZE_MAX as sentinel.
    return make_ready_future(static_cast<size_t>(SIZE_MAX));
  }

  auto shared = std::make_shared<detail::WhenAnySharedVec<VecType>>(first, last);

  // Runs when the winner's .then fires (via shared->f), or inline from get() on the result before
  // any input has finished; see WhenAnyWaiter.
  auto whenComplete = [shared]() -> size_t {
    return shared->waiter.await(
        [&shared]() {
          for (auto& f : shared->vec) {
            if (!FutureAccess::impl(f)->notStarted()) {
              return true;
            }
          }
          return false;
        },
        [&shared]() {
          for (auto& f : shared->vec) {
            auto* impl = FutureAccess::impl(f);
            if (impl->notStarted()) {
              impl->tryRunInline();
              return true;
            }
          }
          return false;
        });
  };

  ResultFuture res(std::move(whenComplete), invoker);

  shared->f = std::move(invoker.savedOffFn);
  for (size_t i = 0; i < shared->vec.size(); ++i) {
    auto& s = shared->vec[i];
    s.then(
        [shared, i](auto&&) {
          if (shared->waiter.claim(i)) {
            shared->f();
          }
        },
        kImmediateInvoker);
  }

  return res;
}

} // namespace detail

template <typename InputIt>
Future<std::vector<typename std::iterator_traits<InputIt>::value_type>> when_all(
    InputIt first,
    InputIt last) {
  detail::InterceptionInvoker interceptor;
  return whenAllIterators(interceptor, first, last);
}

template <typename InputIt>
Future<std::vector<typename std::iterator_traits<InputIt>::value_type>>
when_all(TaskSet& taskSet, InputIt first, InputIt last) {
  detail::TaskSetInterceptionInvoker<TaskSet> interceptor(taskSet);
  return whenAllIterators(interceptor, first, last);
}

template <typename InputIt>
Future<std::vector<typename std::iterator_traits<InputIt>::value_type>>
when_all(ConcurrentTaskSet& taskSet, InputIt first, InputIt last) {
  detail::TaskSetInterceptionInvoker<ConcurrentTaskSet> interceptor(taskSet);
  return whenAllIterators(interceptor, first, last);
}

inline auto when_all() -> Future<std::tuple<>> {
  return make_ready_future(std::tuple<>());
}

inline auto when_all(TaskSet&) -> Future<std::tuple<>> {
  return make_ready_future(std::tuple<>());
}

inline auto when_all(ConcurrentTaskSet&) -> Future<std::tuple<>> {
  return make_ready_future(std::tuple<>());
}

template <class... Futures>
auto when_all(Futures&&... futures) -> Future<std::tuple<std::decay_t<Futures>...>> {
  detail::InterceptionInvoker interceptor;
  return whenAllTuple(interceptor, std::forward<Futures>(futures)...);
}

template <typename... Futures>
auto when_all(TaskSet& taskSet, Futures&&... futures)
    -> Future<std::tuple<std::decay_t<Futures>...>> {
  detail::TaskSetInterceptionInvoker<TaskSet> interceptor(taskSet);
  return whenAllTuple(interceptor, std::forward<Futures>(futures)...);
}

template <typename... Futures>
auto when_all(ConcurrentTaskSet& taskSet, Futures&&... futures)
    -> Future<std::tuple<std::decay_t<Futures>...>> {
  detail::TaskSetInterceptionInvoker<ConcurrentTaskSet> interceptor(taskSet);
  return whenAllTuple(interceptor, std::forward<Futures>(futures)...);
}

template <typename InputIt, typename>
Future<size_t> when_any(InputIt first, InputIt last) {
  detail::InterceptionInvoker interceptor;
  return detail::whenAnyIterators(interceptor, first, last);
}

template <typename InputIt, typename>
Future<size_t> when_any(TaskSet& taskSet, InputIt first, InputIt last) {
  detail::TaskSetInterceptionInvoker<TaskSet> interceptor(taskSet);
  return detail::whenAnyIterators(interceptor, first, last);
}

template <typename InputIt, typename>
Future<size_t> when_any(ConcurrentTaskSet& taskSet, InputIt first, InputIt last) {
  detail::TaskSetInterceptionInvoker<ConcurrentTaskSet> interceptor(taskSet);
  return detail::whenAnyIterators(interceptor, first, last);
}

inline Future<size_t> when_any() {
  return make_ready_future(static_cast<size_t>(SIZE_MAX));
}

inline Future<size_t> when_any(TaskSet&) {
  return make_ready_future(static_cast<size_t>(SIZE_MAX));
}

inline Future<size_t> when_any(ConcurrentTaskSet&) {
  return make_ready_future(static_cast<size_t>(SIZE_MAX));
}

template <typename... Futures>
auto when_any(Futures&&... futures) -> Future<size_t> {
  detail::InterceptionInvoker interceptor;
  return detail::whenAnyTuple(interceptor, std::forward<Futures>(futures)...);
}

template <typename... Futures>
auto when_any(TaskSet& taskSet, Futures&&... futures) -> Future<size_t> {
  detail::TaskSetInterceptionInvoker<TaskSet> interceptor(taskSet);
  return detail::whenAnyTuple(interceptor, std::forward<Futures>(futures)...);
}

template <typename... Futures>
auto when_any(ConcurrentTaskSet& taskSet, Futures&&... futures) -> Future<size_t> {
  detail::TaskSetInterceptionInvoker<ConcurrentTaskSet> interceptor(taskSet);
  return detail::whenAnyTuple(interceptor, std::forward<Futures>(futures)...);
}

} // namespace dispenso
