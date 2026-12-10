# Governance

dispenso is a small project and this document is short by design. It describes
how decisions are actually made, not an aspirational process.

> The project moved from `facebookincubator` to the neutral `dispenso-cpp`
> organisation in December 2026. The move changed where the repository lives,
> not how it is run.

## Roles

- **Contributors** open issues and pull requests; anyone may, and nothing below
  constrains them.
- **Committers** have write access: they review, merge and may object. No review
  quota.
- **Maintainers** are committers who also decide direction: release content and
  timing, and what the project will not do.
- **Active** means a seat-holder who has not resigned, gone emeritus, or been
  removed. **Maintainer involvement** means a maintainer as author or approver.

| Name | GitHub | Role | Affiliation |
|---|---|---|---|
| Brian Budge | @graphicsMan | Maintainer | Independent |
| Pierre Moulon | @SeaOtocinclus | Maintainer | Meta |
| Michael Ranieri | @EscapeZero | Committer | Meta |

The roster records decisions made under this document rather than forming part
of it, so updating it is not an amendment. Affiliations are self-reported.

Administrative access — ownership of the `dispenso-cpp` organisation — is
custodial: no decision-making authority, exercised per maintainer decisions,
except where security or account recovery leaves no time to ask.

## Merging changes

Changes are made by pull request, and required automated checks must pass. One
may be merged once either **reviewed** — a committer other than its author has
approved it — or **noticed**: its author is a committer, no committer has
objected, and the wait below has elapsed.

| Change | Maintainer | Notice wait | Release note |
|---|---|---|---|
| Internal implementation | — | 24h | — |
| Compatible stable-surface addition | — | 24h | Yes |
| Alters unreleased stable surface | — | 24h | Yes |
| Alters the stable surface of the latest tagged release | Yes | 72h | Yes |
| Undisclosed security fix | Yes | none | With the release |
| Documentation only, or trivial | — | none | — |
| Fix for a critical bug | Yes | none | Yes |

A stack of pull requests, each based on the branch of the one below, may be
landed together by the Land stack workflow. It holds each pull request to these
rules and lands each as its own commit, with exactly the tree its checks ran on.

The **stable surface** is public API and ABI, default behaviour, and documented
concurrency guarantees — ordering, forward progress, cancellation, lifetime and
safety. Undocumented scheduling choices and internal threading implementation
are not, and change in the normal course of the work. A pull request that adds
to or alters it must say so.

An addition that could reasonably be expected to break existing documented use
counts as an alteration. The test is reasonable expectation, not bare
possibility; when genuinely unsure, treat it as an alteration and let review
decide.

**Documentation only** means documentation, comments or links, leaving the
stable surface and the project's policies as they were: it may correct what the
documentation says, not change what is promised. GOVERNANCE.md, CONTRIBUTING.md,
the licence and the code of conduct are policy, and take the 24-hour wait.
**Trivial** means a change that cannot alter what the library does or how it is
built for users, such as a typo or formatting, or a revert of a change that
broke the default branch's build or required checks. A **critical bug** makes
released or default-branch code crash, hang, corrupt data or fail to build,
where waiting would leave users exposed; its fix is confined to that bug and
says why it is critical. When unsure whether a change qualifies, it does not.

A change merged without a wait can still be objected to afterwards, and the
objection is handled as for any other change; if it is not resolved, the change
is reverted.

Released promises get 72 hours because downstream builds against them. The
notice route itself accommodates uneven review capacity, keeping the chance to
object without requiring anyone to be present; it is for uncontroversial work,
not a way around review.

- A material change restarts the notice period.
- Objections belong on the pull request, or another durable channel.
- An unresolved objection blocks either route. An author may not resolve one
  against their own change; the active maintainers may, by consensus, having
  engaged with it and recorded the outcome.

If the maintainers cannot agree, the change does not land.

## Neutrality

At least two maintainers must not share an employer; an independent maintainer
satisfies this. Below that, the remaining maintainers say so in the README and
treat recruiting as the priority.

Seats belong to individuals, not employers, and do not lapse on a job change. No
employer may appoint or remove a committer, direct a vote, or hold a controlling
one; several sharing an employer confers no control. An organisation that
depends on dispenso may propose a candidate where its perspective has gone
unrepresented; the maintainers weigh them on the usual criteria and may decline.
It is a right to be heard, not a right to a seat. Meta is the present example.

## Joining and leaving

| Action | Rule |
|---|---|
| Appoint a committer or maintainer | Proposed by any maintainer; consensus of the active, non-recused maintainers, after a reasonable interval to respond |
| Resign or take emeritus | On request, at any time |
| Suspend access in an emergency | Any maintainer or organisation owner, where reasonably necessary to protect the project; temporary, and reported promptly |
| Remove for cause | Majority of the other active maintainers, after notice and an opportunity to respond; the person is recused |
| Move an inactive member to emeritus | Any maintainer, after six months without participation and an unanswered 30 days' notice |
| Reinstate an emeritus member | Any maintainer, on request |
| Amend this document | All active maintainers |

The bar for a seat is sustained contribution and knowing the limits of one's own
knowledge — concurrency bugs are easy to introduce and expensive to find. A
maintainer must also know which changes to decline.

A removal is recorded, publicly or privately as circumstances warrant. Where
recusal would leave no other active maintainer, access may be suspended but
removal waits. Emeritus removes write access and the vote; it is not a
judgement.

If there are no active maintainers left, whoever notices should mark the project
unmaintained in the README and open a pinned issue: saying so does far less harm
than merely appearing maintained.
