/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file future.h
 * @ingroup group_async
 * A file providing Futures, as well as functionality for creating futures, and for how to invoke
 * Futures' closures.
 *
 * See https://en.cppreference.com/w/cpp/experimental/future for details on the API.
 **/

#pragma once

#include <functional>
#include <utility>
#include <vector>

#include <dispenso/detail/future_impl.h>
#include <dispenso/detail/result_of.h>
#include <dispenso/schedulable.h>

namespace dispenso {

namespace detail {
// Coroutine awaiter (see dispenso/coroutine/future_awaitable.h); the only
// friend allowed to move a result out of the shared state via Future::take().
template <typename T>
struct FutureAwaiter;
} // namespace detail

// See https://en.cppreference.com/w/cpp/experimental/future for details on the API.

// TODO(bbudge): Implement ?unwrapping constructor? functionality.

/**
 *  A <code>std::launch</code> policy specifying we won't force asynchronicity.  Opposite of
 * <code>std::launch::async</code>
 **/
constexpr std::launch kNotAsync = static_cast<std::launch>(0);
/**
 * A <code>std::launch</code> policy specifying we won't allow <code>Future::wait_for</code> and
 * <code>Future::wait_util</code> to invoke the Future's underlying functor.  Opposite of
 * <code>std::launch::deferred</code>
 **/
constexpr std::launch kNotDeferred = static_cast<std::launch>(0);

/**
 * A class that implements a hybrid of the interfaces for std::experimental::future, and
 * std::experimental::shared_future.  <code>Future</code> acts like a <code>shared_future</code>,
 * but includes the <code>share</code> function in order to enable generic code that may use the
 * function. See https://en.cppreference.com/w/cpp/experimental/future for more details on the API,
 * but some differences are notable.
 *
 * 1. <code>dispenso::Future</code> are created and set into executors through their constructor, or
 *    through <code>dispenso::async</code>
 * 2. <code>dispenso::future</code> can be shared around like
 *    <code>std::experimental::shared_future</code>, and wait/get functions may be called
 *    concurrently from multiple threads.
 *
 * Future is thread-safe to call into, with the usual caveats (one thread may not be calling
 * anything on the Future while another thread assigns to it or destructs it).  It is thread-safe to
 * assign or destruct on one copy of a Future while making calls on another copy of a Future
 * with the same backing state.
 *
 * Because Future is designed to work well with the dispenso TaskSet and ThreadPool,
 * <code>get</code> and <code>wait</code> run the Future's functor on the calling thread if no
 * thread has started it yet.  This prevents deadlock due to thread pool resource starvation,
 * similar to how TaskSets avoid that flavor of deadlock.  It is important to note that deadlock is
 * still possible due to traditional cyclic dependency, e.g. Future A and Future B which wait on
 * each other.  Just as with a cyclic mutex locking requirement, cyclic Future waits are considered
 * programmer error.
 * See @ref blocking_and_deadlock "Blocking, Waiting, and Deadlock".
 **/
template <typename Result>
class Future : detail::FutureBase<Result> {
  using Base = detail::FutureBase<Result>;

 public:
  /**
   * Construct an invalid Future.
   **/
  Future() noexcept : Base() {}

  /**
   * Move constructor
   *
   * @param f The future to move from.
   **/
  Future(Future&& f) noexcept : Base(std::move(f)) {}
  /** @copydoc Future(Future&&) */
  Future(Base&& f) noexcept : Base(std::move(f)) {}

  /**
   * Copy construct a Future.
   *
   * @param f The existing future to reference.  This essentially increments the reference count on
   * the future's backing state.
   **/
  Future(const Future& f) noexcept : Base(f) {}
  /** @copydoc Future(const Future&) */
  Future(const Base& f) noexcept : Base(f) {}

  /**
   * Construct a Future with callable and a schedulable (e.g. a ThreadPool or TaskSet), and ensure
   * it is scheduled according to the launch policy.
   *
   * @param f a functor with signature <code>Result(void)</code> to be invoked in order for
   * <code>get</code> to return a valid value.
   * @param schedulable A <code>TaskSet</code>, <code>ThreadPool</code>, or similar type that has
   * function <code>schedule</code> that takes a functor with signature <code>void()</code> and
   * <code>ForceQueuingTag</code>.
   * @param asyncPolicy If <code>std::launch::async</code>, the functor will be scheduled through to
   * the underlying thread pool work queue.
   * @param deferredPolicy If <code>std::launch::deferred</code>, <code>wait_for</code> and
   * <code>wait_until</code> may invoke the functor from their calling thread.
   **/
  template <typename F, typename Schedulable>
  Future(
      F&& f,
      Schedulable& schedulable,
      std::launch asyncPolicy = kNotAsync,
      std::launch deferredPolicy = std::launch::deferred)
      : Base(std::forward<F>(f), schedulable, asyncPolicy, deferredPolicy) {}

  /**
   * Move a Future
   *
   * @param f The Future whose backing state will be transferred to this Future.
   **/
  Future& operator=(Future&& f) noexcept {
    Base::move(reinterpret_cast<Base&&>(f));
    return *this;
  }
  /**
   * Copy a Future, which increments the underlying state reference count.
   *
   * @param f The Future whose backing state will be referenced by this Future.
   **/
  Future& operator=(const Future& f) {
    Base::copy(f);
    return *this;
  }

  /**
   * Destruct a Future.  This decrements the shared reference count (if any), and ensures the
   * backing state is destroyed when no more references exist to the backing state.
   **/
  ~Future() = default;

  /**
   * Is this Future valid?
   *
   * @return <code>true</code> if the Future was constructed with a functor/schedulable, with result
   * value, or indirectly from a Future that was constructed one of those ways.  <code>false</code>
   * if the Future was constructed via the default constructor, or indrectly from a Future that was
   * constructed that way.
   **/
  bool valid() const noexcept {
    return Base::valid();
  }

  /**
   * Is the Future ready?
   *
   * @return <code>true</code> if the value associated with this Future has already be computed, and
   * <code>get</code> can return the value immediately.  Returns <code>false</code> if the functor
   * is logically queued, or is in progress.
   **/
  bool is_ready() const {
    return Base::is_ready();
  }

  /**
   * Wait until <code>is_ready</code> is <code>true</code>.
   *
   * @note This function will invoke the functor if it is still logically queued.
   **/
  void wait() const {
    Base::wait();
  }

  /**
   * Wait until <code>is_ready</code> is <code>true</code> or until timing out.
   *
   * @param timeoutDuration The length of time to wait until timing out.  This is relative to the
   * current point in time.
   * @return <code>std::future_status::ready</code> if <code>get</code> can return immediately,
   * <code>std::future_status::timeout</code> if the function timed out while waiting.
   *
   * @note This function may invoke the functor if it is still logically queued, and
   * <code>std::launch::deferred</code> was specified at construction.
   **/
  template <class Rep, class Period>
  std::future_status wait_for(const std::chrono::duration<Rep, Period>& timeoutDuration) const {
    return Base::wait_for(timeoutDuration);
  }

  /**
   * Wait until <code>is_ready</code> is <code>true</code> or until timing out.
   *
   * @param timeoutTime The absolute time to wait until timing out.
   * @return <code>std::future_status::ready</code> if <code>get</code> can return immediately,
   * <code>std::future_status::timeout</code> if the function timed out while waiting.
   *
   * @note This function may invoke the functor if it is still logically queued, and
   * <code>std::launch::deferred</code> was specified at construction.
   **/
  template <class Clock, class Duration>
  std::future_status wait_until(const std::chrono::time_point<Clock, Duration>& timeoutTime) const {
    return Base::wait_until(timeoutTime);
  }

  /**
   * Provide a shared future.  <code>share</code> is here only to provide compatible api with
   * <code>std::experimental::future</code>, but Future already works like std::shared_future.
   **/
  Future share() {
    return std::move(*this);
  }

  /**
   * Get the result of the future functor.  This function blocks until the result is ready.
   *
   * @return A const reference to the result's value.
   **/
  const Result& get() const {
    wait();
    return this->impl_->result();
  }

  /**
   * Schedule a functor to be invoked upon reaching <code>is_ready</code> status, and return
   * a future that will hold the result of the functor.
   *
   * @param f The functor to be executed whose result will be available in the returned
   * <code>Future</code>.  This should have signature <code>Unpecified(Future<Result>&&)</code>.
   * @param sched The Schedulable in which to run the functor.
   * @param asyncPolicy if <code>std::launch::async</code> then the functor will attempt to be
   * queued on the backing work queue of the Schedulable (if any).
   * @param deferredPolicy if <code>std::launch::deferred</code>, <code>wait_for</code> and
   * <code>wait_until</code> of the returned future will be allowed to invoke the functor, otherwise
   * not.
   *
   * @return A future containing the result of the functor.
   **/
  template <typename F, typename Schedulable>
  Future<detail::ResultOf<F, Future<Result>&&>> then(
      F&& f,
      Schedulable& sched,
      std::launch asyncPolicy = kNotAsync,
      std::launch deferredPolicy = std::launch::deferred) {
    Future<detail::ResultOf<F, Future<Result>&&>> retFuture;
    retFuture.impl_ = this->template thenImpl<detail::ResultOf<F, Future<Result>&&>>(
        std::forward<F>(f), sched, asyncPolicy, deferredPolicy);
    return retFuture;
  }
  template <typename F>
  Future<detail::ResultOf<F, Future<Result>&&>> then(F&& f) {
    return then(std::forward<F>(f), globalThreadPool(), kNotAsync, std::launch::deferred);
  }

 private:
  template <typename T>
  Future(T&& t, detail::ReadyTag) {
    this->impl_ = detail::createValueFutureImplReady<Result>(std::forward<T>(t));
  }

  // Internal hook used only by the coroutine awaiter: moves the result out of
  // the shared state. Not part of the public API; on a shared Future, callers
  // must ensure no other copy still needs the result.
  Result take() {
    wait();
    return std::move_if_noexcept(this->impl_->result());
  }

  template <typename T>
  friend Future<std::decay_t<T>> make_ready_future(T&& t);

  template <typename R>
  friend class Future;

  friend struct detail::FutureAwaiter<Result>;
  friend struct detail::FutureAccess;
};

/**
 * @copydoc Future
 */
template <typename Result>
class Future<Result&> : detail::FutureBase<Result&> {
  using Base = detail::FutureBase<Result&>;

 public:
  /** Default constructor. */
  Future() noexcept : Base() {}
  /** Move constructor. */
  Future(Future&& f) noexcept : Base(std::move(f)) {}
  /** @copydoc Future(Future&&) */
  Future(Base&& f) noexcept : Base(std::move(f)) {}
  /** Copy constructor. */
  Future(const Future& f) noexcept : Base(f) {}
  /** @copydoc Future(const Future&) */
  Future(const Base& f) noexcept : Base(f) {}
  /** Construct with callable and schedulable. @see Future<Result>::Future(F&&, Schedulable&,
   * std::launch, std::launch) */
  template <typename F, typename Schedulable>
  Future(
      F&& f,
      Schedulable& schedulable,
      std::launch asyncPolicy = kNotAsync,
      std::launch deferredPolicy = std::launch::deferred)
      : Base(std::forward<F>(f), schedulable, asyncPolicy, deferredPolicy) {}
  Future& operator=(Future&& f) noexcept {
    Base::move(reinterpret_cast<Base&&>(f));
    return *this;
  }
  Future& operator=(const Future& f) {
    Base::copy(f);
    return *this;
  }
  ~Future() = default;
  using Base::is_ready;
  using Base::valid;
  using Base::wait;
  using Base::wait_for;
  using Base::wait_until;

  Future share() {
    return std::move(*this);
  }

  /**
   * Get the result of the future functor.  This function blocks until the result is ready.
   *
   * @return Access to the underlying reference.
   **/
  Result& get() const {
    wait();
    return this->impl_->result();
  }

  template <typename F, typename Schedulable>
  Future<detail::ResultOf<F, Future<Result&>&&>> then(
      F&& f,
      Schedulable& sched,
      std::launch asyncPolicy = kNotAsync,
      std::launch deferredPolicy = std::launch::deferred) {
    Future<detail::ResultOf<F, Future<Result&>&&>> retFuture;
    retFuture.impl_ = this->template thenImpl<detail::ResultOf<F, Future<Result&>&&>>(
        std::forward<F>(f), sched, asyncPolicy, deferredPolicy);
    return retFuture;
  }
  template <typename F>
  Future<detail::ResultOf<F, Future<Result&>&&>> then(F&& f) {
    return then(std::forward<F>(f), globalThreadPool(), kNotAsync, std::launch::deferred);
  }

 private:
  template <typename T>
  Future(std::reference_wrapper<T> t, detail::ReadyTag) {
    this->impl_ = detail::createRefFutureImplReady<Result>(t);
  }

  template <typename X>
  friend Future<X&> make_ready_future(std::reference_wrapper<X> x);

  template <typename R>
  friend class Future;
  friend struct detail::FutureAccess;
};

/**
 * @copydoc Future
 */
template <>
class Future<void> : detail::FutureBase<void> {
  using Base = detail::FutureBase<void>;

 public:
  /** Default constructor. */
  Future() noexcept : Base() {}
  /** Move constructor. */
  Future(Future&& f) noexcept : Base(std::move(f)) {}
  /** @copydoc Future(Future&&) */
  Future(Base&& f) noexcept : Base(std::move(f)) {}
  /** Copy constructor. */
  Future(const Future& f) noexcept : Base(f) {}
  /** @copydoc Future(const Future&) */
  Future(const Base& f) noexcept : Base(f) {}
  /** Construct with callable and schedulable. @see Future<Result>::Future(F&&, Schedulable&,
   * std::launch, std::launch) */
  template <typename F, typename Schedulable>
  DISPENSO_REQUIRES(OnceCallableFunc<F>)
  Future(
      F&& f,
      Schedulable& schedulable,
      std::launch asyncPolicy = kNotAsync,
      std::launch deferredPolicy = std::launch::deferred)
      : Base(std::forward<F>(f), schedulable, asyncPolicy, deferredPolicy) {}
  Future& operator=(Future&& f) noexcept {
    Base::move(reinterpret_cast<Base&&>(f));
    return *this;
  }
  Future& operator=(const Future& f) {
    Base::copy(f);
    return *this;
  }
  ~Future() = default;
  using Base::is_ready;
  using Base::valid;
  using Base::wait;
  using Base::wait_for;
  using Base::wait_until;

  Future share() {
    return std::move(*this);
  }

  /**
   * Block until the functor has been called.
   **/
  void get() const {
    wait();
    this->impl_->result();
  }

  template <typename F, typename Schedulable>
  Future<detail::ResultOf<F, Future<void>&&>> then(
      F&& f,
      Schedulable& sched,
      std::launch asyncPolicy = kNotAsync,
      std::launch deferredPolicy = std::launch::deferred) {
    Future<detail::ResultOf<F, Future<void>&&>> retFuture;
    retFuture.impl_ = this->template thenImpl<detail::ResultOf<F, Future<void>&&>>(
        std::forward<F>(f), sched, asyncPolicy, deferredPolicy);
    return retFuture;
  }
  template <typename F>
  Future<detail::ResultOf<F, Future<void>&&>> then(F&& f) {
    return then(std::forward<F>(f), globalThreadPool(), kNotAsync, std::launch::deferred);
  }

 private:
  Future(detail::ReadyTag) {
    impl_ = detail::createVoidFutureImplReady();
  }

  friend Future<void> make_ready_future();

  template <typename R>
  friend class Future;
  friend struct detail::FutureAccess;
};

// TODO(bbudge): Determine if we should
// a. Expand launch policies, and logically inherit from std::launch and
// b. Whether async should truly mean on a new thread.
// For now we will treat std::launch::async such that we pass ForceQueuingTag

/**
 * Invoke a functor through the global dispenso thread pool.
 *
 * @param policy The bitmask policy for when/how the functor can be invoked.
 * <code>std::launch::async</code> will result in the functor being forced onto a ThreadPool work
 * queue.  <code>std::launch::deferred</code> specifies that <code>Future::wait_for</code> and
 * <code>Future::wait_until</code> may invoke the functor.
 * @param f The functor to be passed, or a function to be executed
 * @param args The remaining arguments that will be passed to <code>f</code>
 **/
template <class F, class... Args>
inline Future<detail::ResultOf<F, Args...>> async(std::launch policy, F&& f, Args&&... args) {
  return Future<detail::ResultOf<F, Args...>>(
      std::bind(std::forward<F>(f), std::forward<Args>(args)...), globalThreadPool(), policy);
}

/**
 * Invoke a functor through the global dispenso thread pool.
 *
 * @param f The functor to be passed, or a function to be executed
 * @param args The remaining arguments that will be passed to <code>f</code>
 **/
template <class F, class... Args>
inline Future<detail::ResultOf<F, Args...>> async(F&& f, Args&&... args) {
  return ::dispenso::async(std::launch::deferred, std::forward<F>(f), std::forward<Args>(args)...);
}

/**
 * Invoke a functor through the specified dispenso thread pool.
 *
 * @param pool The ThreadPool to run the Future.
 * @param policy The bitmask policy for when/how the functor can be invoked.
 * <code>std::launch::async</code> will result in the functor being forced onto a ThreadPool work
 * queue.  <code>std::launch::deferred</code> specifies that <code>Future::wait_for</code> and
 * <code>Future::wait_until</code> may invoke the functor.
 * @param f The functor to be passed, or a function to be executed
 * @param args The remaining arguments that will be passed to <code>f</code>
 **/
template <class F, class... Args>
inline Future<detail::ResultOf<F, Args...>>
async(ThreadPool& pool, std::launch policy, F&& f, Args&&... args) {
  return Future<detail::ResultOf<F, Args...>>(
      std::bind(std::forward<F>(f), std::forward<Args>(args)...), pool, policy);
}

/**
 * Invoke a functor through the specified dispenso thread pool.
 *
 * @param pool The ThreadPool to run the Future.
 * @param f The functor to be passed, or a function to be executed
 * @param args The remaining arguments that will be passed to <code>f</code>
 **/
template <class F, class... Args>
inline Future<detail::ResultOf<F, Args...>> async(ThreadPool& pool, F&& f, Args&&... args) {
  return ::dispenso::async(
      pool, std::launch::deferred, std::forward<F>(f), std::forward<Args>(args)...);
}

/**
 * Invoke a functor through the specified dispenso TaskSet.
 *
 * @param tasks The TaskSet to run the Future.
 * @param policy The bitmask policy for when/how the functor can be invoked.
 * <code>std::launch::async</code> will result in the functor being forced onto a ThreadPool work
 * queue.  <code>std::launch::deferred</code> specifies that <code>Future::wait_for</code> and
 * <code>Future::wait_until</code> may invoke the functor.
 * @param f The functor to be passed, or a function to be executed
 * @param args The remaining arguments that will be passed to <code>f</code>
 **/
template <class F, class... Args>
inline Future<detail::ResultOf<F, Args...>>
async(TaskSet& tasks, std::launch policy, F&& f, Args&&... args) {
  return Future<detail::ResultOf<F, Args...>>(
      std::bind(std::forward<F>(f), std::forward<Args>(args)...), tasks, policy);
}

/**
 * Invoke a functor through the specified dispenso TaskSet.
 *
 * @param tasks The TaskSet to run the Future.
 * @param f The functor to be passed, or a function to be executed
 * @param args The remaining arguments that will be passed to <code>f</code>
 **/
template <class F, class... Args>
inline Future<detail::ResultOf<F, Args...>> async(TaskSet& tasks, F&& f, Args&&... args) {
  return ::dispenso::async(
      tasks, std::launch::deferred, std::forward<F>(f), std::forward<Args>(args)...);
}

/**
 * Invoke a functor through the specified dispenso ConcurrentTaskSet.
 *
 * @param tasks The ConcurrentTaskSet to run the Future.
 * @param policy The bitmask policy for when/how the functor can be invoked.
 * <code>std::launch::async</code> will result in the functor being forced onto a ThreadPool work
 * queue.  <code>std::launch::deferred</code> specifies that <code>Future::wait_for</code> and
 * <code>Future::wait_until</code> may invoke the functor.
 * @param f The functor to be passed, or a function to be executed
 * @param args The remaining arguments that will be passed to <code>f</code>
 **/
template <class F, class... Args>
inline Future<detail::ResultOf<F, Args...>>
async(ConcurrentTaskSet& tasks, std::launch policy, F&& f, Args&&... args) {
  return Future<detail::ResultOf<F, Args...>>(
      std::bind(std::forward<F>(f), std::forward<Args>(args)...), tasks, policy);
}

/**
 * Invoke a functor through the specified dispenso ConcurrentTaskSet.
 *
 * @param tasks The ConcurrentTaskSet to run the Future.
 * @param f The functor to be passed, or a function to be executed
 * @param args The remaining arguments that will be passed to <code>f</code>
 **/
template <class F, class... Args>
inline Future<detail::ResultOf<F, Args...>> async(ConcurrentTaskSet& tasks, F&& f, Args&&... args) {
  return ::dispenso::async(
      tasks, std::launch::deferred, std::forward<F>(f), std::forward<Args>(args)...);
}

/**
 * Invoke a functor on a new thread.
 *
 * @param sched A NewThreadInvoker
 * @param policy The bitmask policy for when/how the functor can be invoked.
 * <code>std::launch::async</code> will result in the functor being forced onto a ThreadPool work
 * queue.  <code>std::launch::deferred</code> specifies that <code>Future::wait_for</code> and
 * <code>Future::wait_until</code> may invoke the functor.
 * @param f The functor to be passed, or a function to be executed
 * @param args The remaining arguments that will be passed to <code>f</code>
 **/
template <class F, class... Args>
inline Future<detail::ResultOf<F, Args...>>
async(NewThreadInvoker sched, std::launch policy, F&& f, Args&&... args) {
  return Future<detail::ResultOf<F, Args...>>(
      std::bind(std::forward<F>(f), std::forward<Args>(args)...), sched, policy);
}

/**
 * Invoke a functor on a new thread.
 *
 * @param sched A NewThreadInvoker.
 * @param f The functor to be passed, or a function to be executed
 * @param args The remaining arguments that will be passed to <code>f</code>
 **/
template <class F, class... Args>
inline Future<detail::ResultOf<F, Args...>> async(NewThreadInvoker sched, F&& f, Args&&... args) {
  return ::dispenso::async(
      sched, std::launch::deferred, std::forward<F>(f), std::forward<Args>(args)...);
}

/**
 * Make a <code>Future</code> in a ready state with the value passed into
 * <code>make_ready_future</code>
 *
 * @param t the value to use to create the returned future.
 **/
template <typename T>
inline Future<std::decay_t<T>> make_ready_future(T&& t) {
  return Future<std::decay_t<T>>(std::forward<T>(t), detail::ReadyTag());
}

/**
 * Make a <code>Future</code> in a ready state with the <code>reference_wrapper</code> passed into
 * <code>make_ready_future</code>
 *
 * @param x the wrapped reference to use to create the returned future.
 **/
template <typename X>
inline Future<X&> make_ready_future(std::reference_wrapper<X> x) {
  return Future<X&>(x, detail::ReadyTag());
}

/**
 * Make a <code>Future<void></code> in a ready state.
 *
 **/
inline Future<void> make_ready_future() {
  return Future<void>(detail::ReadyTag());
}

/**
 * Take a collection of futures, and return a future which will be ready when all input futures are
 * ready.
 *
 * @param first An iterator to the start of the future collection.
 * @param last An iterator to the end of the future collection.
 *
 * @return A Future containing a vector holding copies of the input Futures.  The returned Future
 * will be in ready state when all input Futures are ready.
 *
 **/
template <class InputIt>
Future<std::vector<typename std::iterator_traits<InputIt>::value_type>> when_all(
    InputIt first,
    InputIt last);

/**
 * Take a specific set of futures, and return a future which will be ready when all input futures
 *are ready.
 *
 * @param futures A parameter pack of futures.
 *
 * @return A Future containing a tuple holding copies of the input Futures.  The returned Future
 * will be in ready state when all input Futures are ready.
 *
 **/
template <class... Futures>
auto when_all(Futures&&... futures) -> Future<std::tuple<std::decay_t<Futures>...>>;

/**
 * Take a collection of futures, and return a future which will be ready when all input futures are
 * ready.
 *
 * @param taskSet A task set to register with such that after this call,
 * <code>taskSet::wait()</code> implies that the resultant future <code>is_ready()</code>
 * @param first An iterator to the start of the future collection.
 * @param last An iterator to the end of the future collection.
 *
 * @return A Future containing a vector holding copies of the input Futures.  The returned Future
 * will be in ready state when all input Futures are ready.
 *
 **/
template <class InputIt>
Future<std::vector<typename std::iterator_traits<InputIt>::value_type>>
when_all(TaskSet& taskSet, InputIt first, InputIt last);
/** @overload */
template <class InputIt>
Future<std::vector<typename std::iterator_traits<InputIt>::value_type>>
when_all(ConcurrentTaskSet& taskSet, InputIt first, InputIt last);

/**
 * Take a specific set of futures, and return a future which will be ready when all input futures
 *are ready.
 *
 * @param taskSet A task set to register with such that after this call,
 * <code>taskSet::wait()</code> implies that the resultant future <code>is_ready()</code>
 * @param futures A parameter pack of futures.
 *
 * @return A Future containing a tuple holding copies of the input Futures.  The returned Future
 * will be in ready state when all input Futures are ready.
 *
 **/
template <class... Futures>
auto when_all(TaskSet& taskSet, Futures&&... futures)
    -> Future<std::tuple<std::decay_t<Futures>...>>;

/** @overload */
template <class... Futures>
auto when_all(ConcurrentTaskSet& taskSet, Futures&&... futures)
    -> Future<std::tuple<std::decay_t<Futures>...>>;

/**
 * Take a collection of futures, and return a future which will be ready when any one of the input
 * futures becomes ready.  The result holds the index of the first input future to complete.  Late
 * completions of other inputs do not affect the result.
 *
 * @param first An iterator to the start of the future collection.
 * @param last An iterator to the end of the future collection.
 *
 * @return A Future containing the index (in iterator order) of the first input Future to become
 * ready.  If the input range is empty, returns SIZE_MAX as a sentinel.
 *
 * @note when_any does not cancel the losing inputs.  If they are tasks scheduled into a TaskSet,
 * the caller may use TaskSet::cancel() to ask cooperatively-cancellable tasks to exit early.
 *
 * @note Waiting on the result (get() or wait()) usually returns as soon as any input is ready.
 * When no input has started (every pool thread busy), or the waiting thread is a pool thread or
 * inside a future and the started inputs have not finished within about 1 ms, the wait runs an
 * unstarted input on the calling thread, so it cannot strand; it then returns only once that
 * input's function has returned, even if another input became ready first (the result still names
 * the first). Inputs that take long and must not delay the waiter should be started on threads
 * that are free (std::launch::async on a pool with spare threads) before waiting.
 *
 **/
// The trailing `iterator_traits<InputIt>::value_type` default constrains this
// overload to real iterators. Without it, a two-future call such as
// when_any(f1, f2) would prefer this (InputIt, InputIt) overload over the
// variadic one below and fail; with it, non-iterator arguments drop the
// overload from resolution so the variadic form is selected -- matching
// std::experimental::when_any. (when_all achieves the same via its return type.)
template <class InputIt, class = typename std::iterator_traits<InputIt>::value_type>
Future<size_t> when_any(InputIt first, InputIt last);

/**
 * Take a specific set of futures, and return a future which will be ready when any one of them
 * becomes ready.  The result holds the index (in argument order) of the first to complete.
 *
 * @param futures A parameter pack of futures.
 *
 * @return A Future containing the argument index of the first to become ready.  If no inputs are
 * given, returns SIZE_MAX as a sentinel.
 *
 * @note As for the iterator overload, a wait on the result may run an unstarted input on the
 * calling thread and return only once it finishes.
 **/
template <class... Futures>
auto when_any(Futures&&... futures) -> Future<size_t>;

/** Variant that registers with a TaskSet so that taskSet.wait() implies the result is
 * ready.
 * @overload */
template <class InputIt, class = typename std::iterator_traits<InputIt>::value_type>
Future<size_t> when_any(TaskSet& taskSet, InputIt first, InputIt last);
/** @overload */
template <class InputIt, class = typename std::iterator_traits<InputIt>::value_type>
Future<size_t> when_any(ConcurrentTaskSet& taskSet, InputIt first, InputIt last);
/** @overload */
template <class... Futures>
auto when_any(TaskSet& taskSet, Futures&&... futures) -> Future<size_t>;
/** @overload */
template <class... Futures>
auto when_any(ConcurrentTaskSet& taskSet, Futures&&... futures) -> Future<size_t>;
} // namespace dispenso

#include <dispenso/detail/future_impl2.h>
