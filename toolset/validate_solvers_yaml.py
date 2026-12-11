#!/usr/bin/env python3
# This file is part of PLaSK (https://plask.app) by Photonics Group at TUL
# Copyright (c) 2022 Lodz University of Technology
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, version 3.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

import io
import os
import sys

import jsonschema
import jsonschema.exceptions


def open_utf8(*args, **kwargs):
    try:
        return open(*args, encoding='utf-8', **kwargs)
    except TypeError:
        return open(*args, **kwargs)


try:
    from ruamel.yaml import YAML
except ImportError:
    import yaml as pyyaml

    def load_schema(stream):
        return pyyaml.safe_load(stream)

    def load_instance(stream):
        return pyyaml.safe_load(stream)

    def dump_instance(instance):
        return pyyaml.safe_dump(instance, allow_unicode=True, width=72,
                                default_flow_style=False)

    def print_error(error, name, instance):
        error_format = "Error in {name} on {error_path}:\n\033[36m"\
                       "{bad_instance}\033[00m\n"\
                       "\033[31;01m{message}\033[00m\n\n"
        bad_instance = instance
        for item in error.absolute_path:
            bad_instance = bad_instance[item]
        sys.stderr.write(error_format.format(
            name=name,
            error_path=list(error.absolute_path),
            bad_instance=dump_instance(bad_instance),
            message=error.message,
        ))
else:
    def load_schema(stream):
        return YAML(typ='safe').load(stream)

    def load_instance(stream):
        return YAML(typ='rt').load(stream)

    def dump_instance(instance):
        yaml = YAML()
        yaml.allow_unicode = True
        yaml.width = 72
        yaml.default_flow_style = False
        output = io.StringIO()
        yaml.dump(instance, output)
        return output.getvalue()

    BEFORE = 3
    AFTER = 10

    def print_error(error, name, instance):
        instances = [instance]
        path = list(error.absolute_path)
        for item in path:
            instances.append(instances[-1][item])
        line = None
        for i in range(len(instances) - 1, -1, -1):
            try:
                line = instances[i].lc.line
            except AttributeError:
                if i > 0:
                    try:
                        line = instances[i - 1].lc.data[path[i - 1]][0]
                    except (AttributeError, KeyError, IndexError):
                        pass
                    else:
                        break
            else:
                break
        where = path[-1] if path else ""
        if line is not None:
            with open_utf8(name) as source:
                lines = source.readlines()
            l0, l1 = max(line - BEFORE, 0), min(line + AFTER, len(lines))
            lines = lines[l0:l1]
            sys.stderr.write("Error in {} line {} [{}]:\n".format(
                name, line + 1, where))
            line -= l0
            for i, text in enumerate(lines):
                sys.stderr.write("{}{:4d}:\033[36m{}\033[00m\n".format(
                    '\033[33;01m-> ' if i == line else '   ',
                    l0 + i + 1,
                    text.rstrip(),
                ))
        else:
            sys.stderr.write("Error in {} [{}]:\n\033[36m".format(name, where))
            sys.stderr.write(dump_instance(error.instance))
            sys.stderr.write("\033[00m\n")
        sys.stderr.write("ValidationError: \033[31;01m{}\033[00m\n\n".format(
            error.message))


schema_file = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                           'doc', 'schema', 'solvers.yaml')
with open_utf8(schema_file) as schema_stream:
    schema = load_schema(schema_stream)
validator = jsonschema.validators.validator_for(schema)(schema)


def validate(fname):
    with open_utf8(fname) as source:
        instance = load_instance(source)
    error = jsonschema.exceptions.best_match(validator.iter_errors(instance))
    if error:
        print_error(error, fname, instance)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(validate(sys.argv[1]))
