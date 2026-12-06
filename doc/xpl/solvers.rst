.. _sec-xpl-solvers:

Section <solvers>
=================

.. xml:tag:: <solvers>

This section contains definitions and configuration of the computational solvers and :ref:`data filters <sec-solvers-filters>` used in the computations. Each solver or filter is declared in a separate XML element. The content of such element depends strongly on the particular solver, while the naming convention and common attributes are standardised (although there are differences in attributes of strict computational solvers and :ref:`data filters <sec-solvers-filters>`). The details of this standard representation of XML elements are presented below.

Computational solvers are declared using an XML tag whose name identifies the solver category, e.g. *thermal*, *electrical*, *gain*, or *optical* and a common set of attributes:

.. xml:tag:: <category> []

   Definition of computational solver.

   :attr required name: Solver name. An object with this name is made available to the Python script. (identifier string)
   :attr required solver: Actual solver type. In Python script this defines the class of the solver object.
   :attr lib: Library in which this solver is implemented. For most standard solvers, PLaSK can automatically determine its proper value. For other solver types this attribute is required.

   .. xml:contents::

       The content of each solver depends on its category and type (i.e. the tag name and the value of the solver attribute). It is specified in the following subsections.

Most solvers need to have boundary conditions specified in some form. This is always done in a consistent method described below:

.. toctree::

   boundary_conditions

The available solvers are as follows:

.. toctree::

   solvers/thermal
   solvers/electrical
   solvers/gain
   solvers/optical
   solvers/meta
   filters
