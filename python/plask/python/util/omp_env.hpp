/*
 * This file is part of PLaSK (https://plask.app) by Photonics Group at TUL
 * Copyright (c) 2022 Lodz University of Technology
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, version 3.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 */
#ifndef PLASK__PYTHON__OMP_ENV_H
#define PLASK__PYTHON__OMP_ENV_H

#include <plask/parallel.hpp>

#ifdef OPENMP_FOUND
#include <Python.h>
#include <vector>

namespace plask { namespace python {

struct PythonOmpEnv : public OmpEnv {
    void enable() override {
        auto& states = savedStates();
        states.push_back(nullptr);
        if (Py_IsInitialized() && PyGILState_Check()) states.back() = PyEval_SaveThread();
    }

    void disable() override {
        auto& states = savedStates();
        PyThreadState* state = states.back();
        states.pop_back();
        if (state) PyEval_RestoreThread(state);
    }

  private:
    static std::vector<PyThreadState*>& savedStates() {
        static thread_local std::vector<PyThreadState*> states;
        return states;
    }
};

}}  // namespace plask::python
#endif

#endif  // PLASK__PYTHON__OMP_ENV_H
