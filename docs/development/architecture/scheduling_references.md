# Scheduling references

Publications and projects whose ideas dispenso's scheduling uses or has tried. Code that
implements an idea cites the entry here (by its short name) in a comment, and the CHANGELOG
credits the work when a change that uses it ships. Keep entries short: what we took, where it
lives, and its status (**adopted**, **in progress**, **tried / rejected**, **considered**).

## Work-stealing deques

- **Chase–Lev deque.** D. Chase, Y. Lev. *Dynamic Circular Work-Stealing Deque.* SPAA 2005.
  N. M. Lê, A. Pop, A. Cohen, F. Zappa Nardelli. *Correct and Efficient Work-Stealing for Weak
  Memory Models.* PPoPP 2013.
  Took: the bounded deque in `dispenso/chase_lev_deque.h` (cites both), with Lê et al.'s memory
  orders. Status: **adopted** (public utility).

- **crossbeam-deque.** The Rust work-stealing deque (crossbeam-rs/crossbeam,
  `crossbeam-deque`). Took: on x86, the owner's pop uses a locked swap on `bottom` as its full
  barrier instead of a store and `mfence` (`ChaseLevDeque::try_pop`). Status: **adopted**.

## Fork-join completion

- **citor.** Vitalii Shutov, <https://github.com/Lallapallooza/citor>.
  Took: per-thread mailbox completion for fork-join jobs, and its fork-join numbers as the
  performance bar. Status: **adopted** (credited in CHANGELOG).
