.. _sec-meshes:

*****************
Specifying Meshes
*****************

Concept of meshes and generators
================================

A **mesh** specifies the discrete coordinates used for calculations or
for sampling results. A **mesh generator** constructs a mesh, typically
using the boundaries of objects in a geometry. PLaSK supports both
explicit meshes and generators. Their definitions appear in the XPL
``<grids>`` section:

.. code-block:: xml

   <grids>
     <generator type="rectangular2d" method="divide" name="default">
       <postdiv by="2"/>
     </generator>
   </grids>

This is the generator used in the repository's ``doc/tutorial1.xpl``.
The name ``default`` is subsequently referenced by the solver's
``<mesh ref="default"/>`` setting. The generator and the solver must
support compatible mesh types. Generator options and the exact XML
syntax are documented in :ref:`sec-xpl-grids`.

A mesh used to **sample a provider's output** need not be the same mesh
used internally by the solver. This makes it possible, for example,
to sample a current-density distribution at many closely spaced points
when preparing a plot.

Rectangular meshes
==================

Rectangular meshes use one coordinate axis per dimension. Each axis may
be explicitly listed (**ordered**) or specified by uniformly spaced
points (**regular**). The XPL reference includes one-dimensional axes
and two- and three-dimensional rectangular meshes.

In Python, regular and ordered axes can be constructed as follows:

.. code-block:: python

   from plask import mesh

   regular_axis = mesh.Regular(0.0, 10.0, 101)
   ordered_axis = mesh.Ordered([0.0, 0.1, 0.3, 1.0])

The first example spans 0 to 10 µm with 101 points; the second supplies
four coordinates explicitly. A two-dimensional rectangular mesh can be
constructed from two axes:

.. code-block:: python

   sampling_mesh = mesh.Rectangular2D(
       [-1.0, 0.0, 1.0], [0.0, 0.5, 1.0]
   )

The axis coordinates follow the axes defined for the geometry; the
interpretation of axes and borders is discussed in
:ref:`sec-geometry`. The Python class reference is in
:mod:`plask.mesh`.

Triangular meshes
=================

PLaSK also implements two-dimensional triangular meshes. In XPL,
``<mesh type="triangular2d">`` can describe triangles by their
vertices or by indexed nodes and elements. A triangular mesh generator
using the **Triangle** library is documented under
``type="triangular2d"`` and ``method="triangle"``.

Triangular meshes are not interchangeable with rectangular meshes:
check the supported mesh type of the selected solver before changing
its discretisation. See :ref:`sec-xpl-grids` for the options available
to the triangular mesh generator.

Other meshes
============

The Python bindings include additional specialised mesh types, such as
the three-dimensional ``mesh.ExtrudedTriangular`` class, which combines
a two-dimensional triangular mesh with a vertical axis. Availability
of a mesh class does **not** imply that every solver supports it.

Choosing a mesh
===============

Mesh resolution should resolve the geometric features and field
variations relevant to the physical model. Geometry-based generators
are convenient starting points, but the mesh must still be checked
for the specific simulation. A useful numerical check is to repeat
the calculation with a refined mesh and compare the required outputs.
A difference between successive meshes is evidence of discretisation
sensitivity; its acceptable size depends on the physical problem.

For the full set of mesh and generator attributes, use
:ref:`sec-xpl-grids`. To visualise a mesh in a Python script,
see :ref:`sec-results`.
