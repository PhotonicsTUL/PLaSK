.. _sec-gui:

************************
Graphical User Interface
************************

Starting the graphical editor
=============================

Launch the graphical interface with ``plaskgui`` or its desktop
application entry. It provides structured editing for XPL input
files and can also open Python scripts. The editor and the
``plask`` computation program are separate applications.

The main window offers a **PLaSK** menu for creating and opening
files, saving changes, launching a simulation, examining material
parameters, changing settings, and opening help. These actions
are implemented in ``gui/__init__.py``.

Editing an XPL file
===================

The XPL editor organises a model into tabs corresponding to its
sections. The available sections are:

**Defines**
    Variables used in the model.

**Materials**
    Custom material definitions and properties.

**Geometry**
    Device shapes, materials, transforms, and containers, including
    a graphical geometry preview.

**Meshing**
    Explicit meshes and mesh generators.

**Solvers**
    Solver instances and their configuration.

**Connects**
    Connections between solver output providers and input receivers.

**Script**
    Python code that runs the calculations and processes the results.

The graphical view is convenient for editing object properties and
relationships. The **Toggle source view** action allows you to
inspect or edit the corresponding XML source for a section. These
are two views of the same XPL model; the complete file follows
the structure described in :ref:`sec-xpl`.

If a file cannot be parsed as valid XML, the GUI can fall back to a
source-editing view rather than interpreting its sections. Fix XML
syntax errors before relying on structured editing.

Running a model
===============

Save the model, then choose **Launch** from the PLaSK menu to run it.
The launch action starts the simulation through the GUI's launcher
infrastructure. You can also run the same XPL file from a terminal:

.. code-block:: console

   $ plask model.xpl

An XPL file describes the model and includes a Python script that
controls the computation. Opening or editing a solver configuration
does not, by itself, execute that solver. If a run fails, check the
messages from the launched computation and the solver-specific
configuration and boundary conditions.

Suggested starting points
=========================

The :ref:`sec-tutorials` chapter introduces the GUI with complete
device examples. Consult :ref:`sec-geometry` for the geometry tree,
:ref:`sec-meshes` for meshing, and :ref:`sec-solvers`
for solver configuration and data exchange. The :ref:`sec-Running-PLaSK`
section covers command-line execution.
