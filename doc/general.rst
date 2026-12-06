.. _sec-general:

*************************
General Concepts of PLaSK
*************************

Definitions
===========

A PLaSK simulation is built from several distinct components:

**Geometry**
    Describes the shape and placement of physical objects. Objects can be
    grouped in containers or transformed. See :ref:`sec-geometry`.

**Materials**
    Provide the physical parameters assigned to geometry objects, including
    properties that depend on temperature, composition, or doping.
    See :ref:`sec-materials`.

**Mesh**
    Specifies the points or elements on which a quantity is represented.
    A mesh can be supplied explicitly or created by a mesh generator from a
    geometry. Different solvers and output fields may use different meshes.
    See :ref:`sec-meshes`.

**Solver**
    Implements a numerical or analytical model of a physical phenomenon.
    Solvers have their own configuration and supported geometry/mesh types.
    Their outputs can be supplied as inputs to other solvers.
    See :ref:`sec-solvers`.

**Provider and receiver**
    A provider exposes calculated or prescribed data; a receiver accepts
    data used by a solver. A connection links a provider to a receiver,
    without requiring both solvers to share the same implementation.

**Script**
    Python code that controls the simulation: invoking solvers, iterating
    coupled calculations, inspecting the results, and producing plots or files.

How the components fit together
===============================

A typical XPL file contains the following sections, in this order:
``<defines>``, ``<materials>``, ``<geometry>``, ``<grids>``,
``<solvers>``, ``<connects>``, and ``<script>``.
Each section is optional. The root element is ``<plask>``.
See :ref:`sec-xpl` for the syntax and the precise interpretation
of each section.

The geometry and material definitions describe the device. Meshes and
mesh generators describe discretisation. Solver definitions select physical
models and their boundary conditions. Connections tell solvers where their
input data comes from. **Defining a solver does not, by itself, perform a
calculation**; the Python script controls when computations run.

For example, the shipped ``tutorial1.xpl`` connects a temperature provider
to an electrical solver, and an electrical heat-source provider to a
thermal solver:

.. code-block:: xml

   <connects>
     <connect in="electr.inTemperature" out="therm.outTemperature"/>
     <connect in="therm.inHeat" out="electr.outHeat"/>
   </connects>

The script then calls the solver-specific ``compute()`` methods, checks
their reported errors against their convergence criteria, and repeats the
calculations until both criteria are satisfied. **Iteration and stopping
rules are model-specific**: use the documentation for the chosen solvers
rather than assuming every solver has the same computation method.

Python and XPL workflows
========================

XPL combines XML configuration with a Python control script. It is
especially convenient for editing models in the graphical interface
and for saving a complete simulation description in one file.

PLaSK can also be used from Python. The :mod:`plask.geometry`,
:mod:`plask.mesh`, and :mod:`plask.material` modules provide
the core building blocks. The :func:`plask.loadxpl` function reads
an XPL model and exports the loaded objects to a chosen Python namespace;
:func:`plask.runxpl` loads and executes an XPL script in a separate
namespace. These operations are different: use ``loadxpl()`` to inspect
or extend a model from Python, and ``runxpl()`` when the XPL script
itself should be executed.

A simple workflow is to start with a supplied example, confirm that it
runs, and only then change geometry, material parameters, solver settings,
or meshing. When reporting numerical results, record the input
parameters, solver configuration, mesh resolution, and convergence
criteria. These determine what a numerical result means and whether
it can be reproduced.

Related chapters
================

Read :ref:`sec-tutorials` for complete worked examples,
:ref:`sec-xpl-solvers` for solver declarations,
:ref:`sec-xpl-connects` for provider/receiver connections,
and :ref:`sec-results` for output handling.
