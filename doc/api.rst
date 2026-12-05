.. _sec-api:

################
PLaSK Python API
################

The PLaSK Python API consists of two parts: the :mod:`plask` package and its submodules, which provide core geometry, mesh and material functionality; and separate packages exposing computational solvers implemented in binary libraries. This separation allows applications to load only the solver libraries they need.

This section provides the API reference for both parts, generated from their Python docstrings.

.. toctree::
   :maxdepth: 3

   api/plask
   api/solvers
