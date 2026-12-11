# Contributing to dispenso
We want to make contributing to this project as easy and transparent as
possible.  There is a design ethos behind the library, so it is recommended to reach out via a GitHub 
issue on the project to discuss non-trivial changes you may wish to make.  These changes include, for 
example, wanting to change existing API, wanting to furnish a new utility, or wanting to change 
underlying behavior substantially.  Let's avoid situations where you put in a lot of hard work, only 
to have to change it substantially or get your pull request rejected.

## Our Development Process
Pull requests are reviewed and merged here on GitHub, where CI builds and tests every change across
Linux, macOS and Windows; see [GOVERNANCE.md](GOVERNANCE.md) for how changes get merged. A copy of
dispenso is also synced into Meta's monorepo, where it is built with Buck and used by many projects.

## Pull Requests
We actively welcome your pull requests.

1. Fork the repo and create your branch from `main`.
2. If you've added code that should be tested, add tests.
3. If you've changed APIs, update the documentation.
4. Ensure the test suite passes.
5. Utilize clang-format.
6. Sign off every commit (see [Developer Certificate of Origin](#developer-certificate-of-origin-dco)).

A change too large to review in one piece can be sent as a stack: a chain of
pull requests, each based on the branch of the one below it, with the bottom
one based on `main`. Each is reviewed on its own and lands as its own commit.
A committer lands the stack, or its reviewed lower part, with the Land stack
workflow; see
[docs/development/process/landing_stacks.md](docs/development/process/landing_stacks.md).

## Developer Certificate of Origin (DCO)
Contributions are accepted under the [Developer Certificate of Origin](https://developercertificate.org/),
version 1.1. By signing off a commit you certify that you wrote it, or otherwise have the right to
submit it under the project's license. There is no agreement to sign in advance.

Sign off by adding a line to the end of each commit message:

```
Signed-off-by: Your Name <you@example.com>
```

`git commit -s` adds it for you, from your `user.name` and `user.email`. The name and email must
match the commit's author; GitHub's noreply address is fine if you prefer not to publish your own.
A check on each pull request reports any commit without a matching sign-off. To fix one, amend it
with `git commit --amend -s` (or `git rebase --signoff main` for several) and force-push the branch.

Contributions made before the project moved to dispenso-cpp were accepted under Meta's Contributor
License Agreement.

## Issues
We use GitHub issues to track public bugs. Please ensure your description is
clear and has sufficient instructions to be able to reproduce the issue.

Please do not file a public issue for a security bug. Report it privately through
GitHub's [private vulnerability reporting](https://github.com/dispenso-cpp/dispenso/security/advisories/new)
instead, so a fix can be prepared before the problem is disclosed.

## Coding Style  
* 2 spaces for indentation rather than tabs
* 100 character line length
* Member variables have trailing underscore_
* BigCamelCase for classes and structs, and smallCamelCase for functions and variables (exception is if you are trying to match a substantial part of a standard library interface).
* [1TBS braces](https://en.wikipedia.org/wiki/Indentation_style#Variant:_1TBS_(OTBS))
* Most of all, try to be consistent with the surrounding code.  Please run clang-format (the
  repository's `.clang-format` defines the style) before submitting; CI does not check it.

## License and copyright
By contributing to dispenso, you agree that your contributions will be licensed
under the MIT license in the LICENSE file in the root directory of this source tree.
You keep the copyright in your contributions.

* Do not remove or change existing copyright notices. Code written before the move
  to dispenso-cpp keeps its `Copyright (c) Meta Platforms, Inc. and affiliates.` line.
* Please don't add personal copyright lines to files you edit; the git history records
  who wrote what.
* A new file starts with this header, in the file's comment style:

  ```
  /*
   * Copyright (c) The dispenso Authors.
   *
   * SPDX-License-Identifier: MIT
   */
  ```

  "The dispenso Authors" means everyone who has contributed to the project. A new file
  that mostly moves or adapts existing code also keeps that code's notice.
* Code taken from elsewhere keeps its original notice and must be under a license
  compatible with MIT. Say where it came from in the pull request.
