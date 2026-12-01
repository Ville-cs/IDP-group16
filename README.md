<!--
SPDX-FileCopyrightText: 2025 Joni Hyttinen <joni.hyttinen@uef.fi>

SPDX-License-Identifier: CC-BY-NC-SA-4.0
-->

# Team members

- Ville Poikela
- Joni Niiranen
- Viet Nguyen
- Tejaswini Shekharaswamy

# Signal analyzer template

This repository contains a project template that can be used as a base for your
own solution. The application is written in [Python](https://www.python.org) and
[Qt for Python](https://doc.qt.io/qtforpython-6/), and utilizes [numpy](https://numpy.org/)
for computational tasks.

## Python and virtual environments

### Setting up a uv virtual environment

This approach uses the system Python. We recommend that you first install a
tool to manage Python applications: [pipx](https://pypa.github.io/pipx/). The **pipx**-tool is used to
install Python applications in their own dedicated virtual environments.

- Install **pipx**

  `python3.14 -m pip install --user pipx`

The project is described in **pyproject.toml**, which includes descriptions of
the needed dependencies and scripts to run the project for [uv](https://docs.astral.sh/uv/)
packaging and dependency management tool.

- Install **uv**

  `pipx install uv`

- Download or `git clone` the project on your system
- In the project folder, create the project virtual environment

  `uv sync`

- Open the project in your chosen development environment and use uv integration,
  if such is available, to manage the virtual environment.

## Running the application

If **uv** was used to create the virtual environment, the application can
be run with command from the project directory.

`uv run signal_app`

A GUI window will appear. 

Use **File -> Open** in File menu. 

Use **File -> Convert** in File menu. This function will help us reduce the loading time, especially for big files

After that, press the Start and the visualization of data will appeared.

Here is some notes for visualization:

Y-axis: the value of data which is draw by blue

X-axis: time

Peak value: marked by red

Baseline: marked by green

The total number of peak detected

If you would like to stop the visualization, press the Stop button.

## Fully Clear

If you would like to full clear the virtual environment, please delete the folder .venv in the same parent folder
of data or src folder by using the command
```bash
rm -rf .venv
```

## File tree

- signal_app

  The source code for the project.
  - \_\_init\_\_.py

    Package initialization code. Empty file.

  - signal_analyzer.py

    A signal analyzer class whose instances are run in worker threads.
    Communicates with the user interface code through signals.

  - signal_app_main_window.py

    The main class of the application. Composes the main window and contains
    program main methods. The main widget is in a separate class.

  - signal_app_widget.py

    The main widget of the application. The instantiated main class of the
    application creates an instance of this class as its center widget.

  - signal_window_chart_widget.py

    A simple chart widget for showing a signal.

  - worker.py

    A helper class to construct worker threads.

  - worker_signals.py

    A helper class' helper class. Defines the signals that a worker thread
    may emit after a successful completion, an exception, or for progress
    indication.

- pyproject.toml

  Project file for `uv`-build system.

- uv.lock

  The exact Python packages that are or should be installed in a virtual
  environment managed by `uv`.

- README.md

  This file.
