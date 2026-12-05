.. _sec-introduction:

************
Introduction
************

.. _sec-Installation:

Installation
------------

Download a build for your operating system from `get.plask.app
<https://get.plask.app/>`_. Select the package for your distribution and,
where applicable, the Python version installed on your system. Installation
requirements may change between releases; use the instructions accompanying
the selected build rather than instructions for an older release.

.. _sec-Installation-Windows:

Windows
^^^^^^^

Install a 64-bit Python distribution supported by the selected PLaSK build.
The Windows downloads are labelled by Python version: **the Python version
must match the PLaSK package**. The download page provides the current
Anaconda and installation instructions. Install the matching 64-bit PLaSK
package afterwards.

.. note::

   Do not assume that a Python version required by an older PLaSK release is
   still required by the current release. Check the version stated next to
   the download.

.. _sec-Installation-Linux:

Linux systems
^^^^^^^^^^^^^

Choose the package matching your Linux distribution and release. Packages
are available for several Debian/Ubuntu releases and for Arch/Manjaro; see
`the download page <https://get.plask.app/>`_ for the currently supported
versions, dependencies, and installation commands.

For a downloaded Debian package, follow the dependency instructions on that
page and install the package using your system package manager. For a
downloaded Arch package, follow the corresponding Arch/Manjaro instructions.
Do not install packages built for a different distribution release.

.. _sec-Running-PLaSK:

Running PLaSK from the command line
-----------------------------------

PLaSK includes the ``plask`` command-line program. With no script or command
specified, it starts an interactive Python console. To run an XPL input file
or a Python script, pass its path as an argument:

.. code-block:: console

   $ plask vcsel.xpl
   $ plask analysis.py

Additional arguments after the filename are passed to the script through
``sys.argv``. For example:

.. code-block:: console

   $ plask vcsel.xpl 10

On Windows, run ``plask.exe`` from its installation directory, or add that
directory to ``PATH`` to invoke it from any command prompt.

The command-line interface can also be used from batch scripts and cluster
job schedulers. Use absolute paths when the working directory is not known
in advance.

In the interactive console, you can inspect the Python API and execute an
XPL file:

.. code-block:: python

   help(plask)
   runxpl('vcsel.xpl')

Use ``exit()`` to leave the console. With IPython installed, the prompt may
have the form ``In [1]:``; the ordinary Python prompt is ``>>>``.

The command-line options are implemented in ``python/exe_main.cpp``. Common
options include:

.. option:: -h, --help

   Print the available command-line options and exit.

.. option:: -l loglevel

   Force a logging level, overriding the value specified in an XPL file.
   Supported levels include ``error``, ``error_detail``, ``warning``,
   ``important``, ``info``, ``result``, ``data``, ``detail``, and ``debug``.
   The ``ansi`` and ``mono`` values control log colouring.

.. option:: -p

   Interpret the input file as Python regardless of its extension.
   Cannot be combined with ``-x``.

.. option:: -x

   Interpret the input file as XPL regardless of its extension.
   Cannot be combined with ``-p``.

.. option:: -c command

   Execute the supplied Python command instead of a script file.

.. option:: -m module

   Execute a Python module as a script.

.. option:: -i

   Force the interactive console.

.. option:: -u

   Use unbuffered standard output and standard error.

.. option:: -V, --version

   Print the version number and exit.

.. option:: -D variable=value

   Override a variable defined in the XPL ``<defines>`` section when
   running an XPL file. This option can be repeated.

.. option:: variable=value

   An alternative form of an XPL definition override, parsed before the
   script filename.

Run ``plask --help`` for the complete option list for your installed build.

Running the PLaSK GUI
---------------------

The graphical editor is launched using ``plaskgui`` or the desktop
application entry, when installed. It can edit XPL input files and launch
computations. See :ref:`sec-gui` for the interface and its workflow.
