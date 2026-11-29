.. highlight:: shell

============
Contributing
============

Contributions are welcome, and they are greatly appreciated! Every little bit
helps, and credit will always be given.

You can contribute in many ways:

Types of Contributions
----------------------

Report Bugs
~~~~~~~~~~~

Report bugs at https://github.com/tawnkramer/gym-donkeycar/issues.

If you are reporting a bug, please include:

* Your operating system name and version.
* Any details about your local setup that might be helpful in troubleshooting.
* Detailed steps to reproduce the bug.

Fix Bugs
~~~~~~~~

Look through the GitHub issues for bugs. Anything tagged with "bug" and "help
wanted" is open to whoever wants to implement it.

Implement Features
~~~~~~~~~~~~~~~~~~

Look through the GitHub issues for features. Anything tagged with "enhancement"
and "help wanted" is open to whoever wants to implement it.

Write Documentation
~~~~~~~~~~~~~~~~~~~

Gymnasium Environments for Donkey Car could always use more documentation, whether as part of the
official Gymnasium Environments for Donkey Car docs, in docstrings, or even on the web in blog posts,
articles, and such.

Submit Feedback
~~~~~~~~~~~~~~~

The best way to send feedback is to file an issue at https://github.com/tawnkramer/gym-donkeycar/issues.

If you are proposing a feature:

* Explain in detail how it would work.
* Keep the scope as narrow as possible, to make it easier to implement.
* Remember that this is a volunteer-driven project, and that contributions
  are welcome :)

Get Started!
------------

Ready to contribute? Here's how to set up `gym_donkeycar` for local development.

1. Fork the `gym_donkeycar` repo on GitHub.
2. Clone your fork locally::

    $ git clone git@github.com:your_name_here/gym-donkeycar.git

3. Install your local copy and the test tools into a virtualenv::

    $ python -m venv .venv
    $ . .venv/bin/activate
    $ python -m pip install -e ".[tests]"

4. Create a branch for local development::

    $ git checkout -b name-of-your-bugfix-or-feature

   Now you can make your changes locally.

5. When you're done making changes, check formatting, lint, and the tests::

    $ python -m black --check -l 127 gym_donkeycar tests docs/conf.py setup.py examples
    $ python -m isort --check-only gym_donkeycar tests docs/conf.py setup.py examples
    $ python -m ruff check gym_donkeycar tests docs/conf.py setup.py examples --select=E9,F63,F7,F82
    $ python -m pytest tests/

   The ``tests`` extra installs pytest and the formatting and lint tools.

6. Commit your changes and push your branch to GitHub::

    $ git add .
    $ git commit -m "Your detailed description of your changes."
    $ git push origin name-of-your-bugfix-or-feature

7. Submit a pull request through the GitHub website.

Pull Request Guidelines
-----------------------

Before you submit a pull request, check that it meets these guidelines:

1. The pull request should include tests.
2. If the pull request adds functionality, the docs should be updated. Put
   your new functionality into a function with a docstring, and add the
   feature to the list in README.md.
3. The pull request should work on the supported Python versions (currently
   Python 3.8 and newer). Run the test suite locally on the versions you can
   verify.

Tips
----

To run a subset of tests::

    $ python -m pytest tests/test_gym_donkeycar.py

To run one test module::

    $ python -m pytest tests/core/test_client_decode.py


Deploying
---------

A reminder for the maintainers on how to deploy.
Make sure all your changes are committed (including an entry in HISTORY.rst).
Then run::

$ bumpversion patch # possible: major / minor / patch
$ git push
$ git push --tags

The maintainers can then publish to PyPI after review and verification.

WARNING: Ensure tests have passed on `branch` before cutting a release with `bumpversion && git push --tags`. 

If the deploy build flakes, you will need run `bumpversion` and `git push --tags` again. 
