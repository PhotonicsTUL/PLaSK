.. _sec-results:

********************
Working with Results
********************

Accessing computed fields
=========================

Solver output providers expose calculated quantities. Many field
providers can be called with a mesh on which to evaluate the result.
For instance, the thermal solver from the first tutorial provides a
temperature field:

.. code-block:: python

   temperature = therm.outTemperature(therm.mesh)

The returned object is a ``plask.Data`` instance containing the
sampled values and an associated mesh. The provider interface and
supported output quantities depend on the solver. Consult its Python
API reference for argument types, units, and valid components.

Creating plots of the results
=============================

PLaSK supplies plotting helpers based on Matplotlib. The first
tutorial demonstrates the following sequence:

.. code-block:: python

   temperature = therm.outTemperature(therm.mesh)

   plot_field(temperature, 12)
   plot_geometry(GEO["main"])
   colorbar()
   show()

``plot_field()`` draws a scalar field as a colour plot; the
second positional argument specifies the number of contour levels.
``plot_geometry()`` overlays the device geometry, and ``colorbar()``
and ``show()`` are Matplotlib functions available in the PLaSK
scripting environment.

Other helpers include:

* ``plot_profile()`` for plotting a field profile.
* ``plot_mesh()`` for displaying the underlying mesh.
* ``plot_vectors()`` for vector fields.
* ``plot_stream()`` for streamlines of vector data.
* ``plot_boundary()`` for visualising boundary conditions.

Not every helper supports every mesh or field type. In particular,
the implementation of ``plot_stream()`` requires regular axes for
rectangular meshes. Check the function reference in
:ref:`sec-api` when choosing a plot type.

Storing and retrieving results
==============================

PLaSK includes ``save_field()`` and ``load_field()`` for storing
field values **together with their mesh** in HDF5. The correct
argument order for saving is ``save_field(field, file, path, ...)``:
the field comes first, then the filename.

.. code-block:: python

   temperature = therm.outTemperature(therm.mesh)

   save_field(temperature, "results.h5", "temperature", mode="w")

   restored = load_field("results.h5", "temperature")
   plot_field(restored)

The HDF5 path identifies a group holding both the sampled values
and the associated mesh. Setting ``mode="w"`` creates or
overwrites the file; the default save mode is ``"a"`` (append).
Use a distinct HDF5 path when saving another field in the same file.

The HDF5 implementation supports rectangular two- and three-dimensional
meshes. Do not assume that every specialised mesh type can be saved and
restored by these helpers.
If a model uses an unsupported mesh, extract and store the results
using an appropriate format explicitly.

See :func:`plask.save_field` and :func:`plask.load_field`
for the exact function arguments and the full API.
