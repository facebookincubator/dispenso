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

## Loop scheduling

- **Callisto-RTS.** T. Harris, S. Kaestle. *Callisto-RTS: Fine-Grain Parallel Loops.* USENIX ATC 2015.
  Took: kAdaptive's contiguous stripes, one per worker, consumed front to back by the owner, with
  idle workers claiming from peers' stripes (same-L3 victims first) and has-work bitmasks to skip
  exhausted ones (`dispenso/detail/par_for_stripe.h`, introduced in fc8c56b, 2026-06-05). The
  fork-join kAdaptive job (`dispenso/detail/par_for_adapt.h`) keeps the stripes and adds time-sized
  claims and back-half steals. Status: **adopted**.

## Granularity control

- **Lazy binary splitting.** A. Tzannes, G. C. Caragea, R. Barua, U. Vishkin. *Lazy Binary-Splitting:
  A Run-Time Adaptive Work-Stealing Scheduler.* PPoPP 2010. <https://umiacs.umd.edu/node/17986>
  Took: expose new work only when it is wanted (otherwise keep it local); kAdaptive's time-sized
  claims are in its spirit (driven by measured time rather than iteration counts).
  Status: **adopted** in spirit (kAdaptive).

- **Guided self-scheduling.** C. D. Polychronopoulos, D. J. Kuck. *Guided Self-Scheduling: A Practical
  Scheduling Scheme for Parallel Supercomputers.* IEEE Transactions on Computers, 1987.
  Took: claims that shrink as a loop drains; kAdaptive sizes claims by time instead.
  Status: **adopted** in spirit (kAdaptive).

## Placement

- **Locality-aware stealing.** Q. Chen, M. Guo et al. *LAWS: Locality-Aware Work-Stealing for
  Multi-socket Multi-core Architectures* (2014; venue to confirm),
  <https://www.cs.sjtu.edu.cn/~chen-quan/PDF/Conferences/C5.pdf>; V. Kumar, *PufferFish*, HiPC 2020
  (<https://vivkumar.github.io/papers/hipc2020.pdf>).
  Took: socket-first victim order, which kAdaptive's topology-ordered steals follow.
  Status: **adopted** in spirit.

- **Van der Corput probes.** A low-discrepancy sequence for spreading probes evenly over all slots
  while guaranteeing every slot is eventually probed; kAdaptive's last-resort steals use it.
  Status: **adopted**.

## Fork-join completion

- **citor.** Vitalii Shutov, <https://github.com/Lallapallooza/citor>.
  Took: per-thread mailbox completion for fork-join jobs, and its fork-join numbers as the
  performance bar. Status: **adopted** (credited in CHANGELOG).
