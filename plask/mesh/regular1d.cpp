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
#include "regular1d.hpp"

#include "../log/log.hpp"

namespace plask {

RegularAxis &RegularAxis::operator=(const RegularAxis &src) {
    bool resized = points_count != src.points_count;
    lo = src.lo; _step = src._step; points_count = src.points_count;
    if (resized) fireResized(); else fireChanged();
    return *this;
}

void RegularAxis::reset(double first, double last, std::size_t points_count) {
    lo = first;
    _step = (last - first) / ((points_count>1)?double(points_count-1):1.);
    bool resized = this->points_count != points_count;
    this->points_count = points_count;
    if (resized) fireResized(); else fireChanged();
}

namespace {

template <typename BeforeBound>
std::size_t findRegularBound(const RegularAxis& axis, double point, bool upper, BeforeBound before_bound) {
    const std::size_t size = axis.size();
    if (size == 0) return 0;
    if (size == 1 || axis.step() == 0.) return before_bound(axis.first()) ? size : 0;

    const double position = (point - axis.first()) / axis.step();
    const double estimate = upper ? std::floor(position) + 1. : std::ceil(position);
    std::size_t index = 0;
    if (estimate >= double(size))
        index = size;
    else if (estimate > 0.)
        index = static_cast<std::size_t>(estimate);

    // Check the actual coordinates. Reversing the coordinate calculation can round to
    // either side of an exact node, and several nodes can round to the same coordinate.
    if ((index == 0 || before_bound(axis[index - 1])) &&
        (index == size || !before_bound(axis[index])))
        return index;
    return std::partition_point(axis.begin(), axis.end(), before_bound) - axis.begin();
}

} // namespace

std::size_t RegularAxis::findIndex(double to_find) const {
    const bool increasing = _step >= 0.;
    return findRegularBound(*this, to_find, false, [=](double node) {
        return increasing ? node < to_find : node > to_find;
    });
}

std::size_t RegularAxis::findUpIndex(double to_find) const {
    const bool increasing = _step >= 0.;
    return findRegularBound(*this, to_find, true, [=](double node) {
        return increasing ? !(to_find < node) : !(to_find > node);
    });
}

void RegularAxis::writeXML(XMLElement &object) const {
    object.attr("type", "regular").attr("start", first()).attr("stop", last()).attr("num", size());
}

bool RegularAxis::isIncreasing() const
{
    return step() >= 0;
}

shared_ptr<MeshAxis> RegularAxis::getMidpointAxis() const
{
    beforeCalcMidpointMesh();
    auto result = plask::make_shared<RegularMesh1D>(*this);
    //if (this->points_count > 0) { //beforeCalcMidpointMesh() throws exception if this is not true
        --result->points_count;
        result->lo += _step * 0.5;
    //}
    return result;
    //return plask::make_shared<RegularMesh1D>(this->first() + this->step() * 0.5, this->last() - this->step() * 0.5, this->points_count - 1);
}

bool RegularAxis::hasSameNodes(const MeshD<1> &to_compare) const {
    if (const RegularAxis* c = dynamic_cast<const RegularAxis*>(&to_compare))
        return *this == *c;  // this will call == operator from RegularAxis
    return MeshAxis::hasSameNodes(to_compare);
}

shared_ptr<RegularMesh1D> readRegularMeshAxis(XMLReader& reader) {
    double start = reader.requireAttribute<double>("start");
    double stop = reader.requireAttribute<double>("stop");
    size_t count = reader.requireAttribute<size_t>("num");
    reader.requireTagEnd();
    return plask::make_shared<RegularMesh1D>(start, stop, count);
}

shared_ptr<RegularMesh1D> readRegularMesh1D(XMLReader& reader) {
    reader.requireTag("axis");
    auto result = readRegularMeshAxis(reader);
    reader.requireTagEnd();
    return result;
}

RegisterMeshReader regularmesh_reader("regular", readRegularMesh1D);


shared_ptr<RegularMesh1D> readRegularMesh1D_obsolete(XMLReader& reader) {
    writelog(LOG_WARNING, "Mesh type \"{0}\" is obsolete, use \"regular\" instead.", reader.requireAttribute("type"));
    return readRegularMesh1D(reader);
}
RegisterMeshReader regularmesh1d_reader("regular1d", readRegularMesh1D_obsolete);

}
