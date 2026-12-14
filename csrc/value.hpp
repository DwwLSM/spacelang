#pragma once

#include <cmath>
#include <cstdint>
#include <utility>

#include <Python.h>
#include <pybind11/pybind11.h>

namespace spacelang {

namespace py = pybind11;

struct Value {
    enum class Tag : std::uint8_t { INT, FLOAT, BOOL, NONE, PYOBJ, UNINIT };

    union Payload {
        std::int64_t i;
        double f;
        bool b;
        PyObject* obj;

        Payload() noexcept : i(0) {}
    };

    Tag tag = Tag::NONE;
    Payload data;

    Value() noexcept = default;
    explicit Value(std::int64_t value) noexcept : tag(Tag::INT) { data.i = value; }
    explicit Value(double value) noexcept : tag(Tag::FLOAT) { data.f = value; }
    explicit Value(bool value) noexcept : tag(Tag::BOOL) { data.b = value; }

    static Value uninit() noexcept {
        Value result;
        result.tag = Tag::UNINIT;
        return result;
    }

    static Value from_borrowed_pyobj(PyObject* obj) noexcept {
        Value result;
        result.tag = Tag::PYOBJ;
        result.data.obj = obj;
        Py_INCREF(obj);
        return result;
    }

    static Value from_stolen_python(PyObject* raw) noexcept {
        if (raw == Py_None) {
            Py_DECREF(raw);
            return Value();
        }
        if (PyBool_Check(raw)) {
            const bool flag = (raw == Py_True);
            Py_DECREF(raw);
            return Value(flag);
        }
        if (PyLong_CheckExact(raw)) {
            const auto integer = PyLong_AsLongLong(raw);
            if (PyErr_Occurred()) {
                PyErr_Clear();
            } else {
                Py_DECREF(raw);
                return Value(static_cast<std::int64_t>(integer));
            }
        }
        if (PyFloat_CheckExact(raw)) {
            const auto floating = PyFloat_AS_DOUBLE(raw);
            if (!std::isnan(floating)) {
                Py_DECREF(raw);
                return Value(floating);
            }
        }
        Value result;
        result.tag = Tag::PYOBJ;
        result.data.obj = raw;
        return result;
    }

    static Value from_python(py::handle value) noexcept {
        PyObject* ptr = value.ptr();
        if (ptr == Py_None) {
            return Value();
        }
        if (PyBool_Check(ptr)) {
            return Value(ptr == Py_True);
        }
        if (PyLong_CheckExact(ptr)) {
            const auto integer = PyLong_AsLongLong(ptr);
            if (PyErr_Occurred()) {
                PyErr_Clear();
            } else {
                return Value(static_cast<std::int64_t>(integer));
            }
        }
        if (PyFloat_CheckExact(ptr)) {
            const auto floating = PyFloat_AS_DOUBLE(ptr);
            if (!std::isnan(floating)) {
                return Value(floating);
            }
        }
        Value result;
        result.tag = Tag::PYOBJ;
        result.data.obj = ptr;
        Py_INCREF(ptr);
        return result;
    }

    Value(const Value& other) noexcept : tag(other.tag), data(other.data) {
        if (tag == Tag::PYOBJ) {
            Py_INCREF(data.obj);
        }
    }

    Value(Value&& other) noexcept : tag(other.tag), data(other.data) {
        other.tag = Tag::NONE;
    }

    // Explicit copy/move assignment avoids copy-and-swap overhead when both
    // operands are unboxed primitives.
    Value& operator=(const Value& other) noexcept {
        if (this == &other) {
            return *this;
        }
        if (tag != Tag::PYOBJ && other.tag != Tag::PYOBJ) {
            tag = other.tag;
            data = other.data;
            return *this;
        }
        PyObject* old_obj = (tag == Tag::PYOBJ) ? data.obj : nullptr;
        if (other.tag == Tag::PYOBJ) {
            Py_INCREF(other.data.obj);
        }
        tag = other.tag;
        data = other.data;
        Py_XDECREF(old_obj);
        return *this;
    }

    Value& operator=(Value&& other) noexcept {
        if (this == &other) {
            return *this;
        }
        PyObject* old_obj = (tag == Tag::PYOBJ) ? data.obj : nullptr;
        tag = other.tag;
        data = other.data;
        other.tag = Tag::NONE;
        Py_XDECREF(old_obj);
        return *this;
    }

    ~Value() {
        if (tag == Tag::PYOBJ) {
            PyObject* old_obj = data.obj;
            tag = Tag::NONE;
            Py_XDECREF(old_obj);
        }
    }

    void swap(Value& other) noexcept {
        const auto temporary = data;
        data = other.data;
        other.data = temporary;
        const auto previous_tag = tag;
        tag = other.tag;
        other.tag = previous_tag;
    }

    PyObject* to_python_new_ref() const {
        switch (tag) {
            case Tag::INT: {
                PyObject* obj = PyLong_FromLongLong(data.i);
                if (obj == nullptr) {
                    throw py::error_already_set();
                }
                return obj;
            }
            case Tag::FLOAT: {
                PyObject* obj = PyFloat_FromDouble(data.f);
                if (obj == nullptr) {
                    throw py::error_already_set();
                }
                return obj;
            }
            case Tag::BOOL: {
                PyObject* obj = data.b ? Py_True : Py_False;
                Py_INCREF(obj);
                return obj;
            }
            case Tag::NONE:
                Py_INCREF(Py_None);
                return Py_None;
            case Tag::PYOBJ:
                Py_INCREF(data.obj);
                return data.obj;
            case Tag::UNINIT:
                throw py::value_error("attempted to convert uninitialized SpaceLang Value");
        }
        throw py::type_error("invalid SpaceLang Value tag");
    }

    py::object to_python() const {
        switch (tag) {
            case Tag::INT:
                return py::int_(data.i);
            case Tag::FLOAT:
                return py::float_(data.f);
            case Tag::BOOL:
                return py::bool_(data.b);
            case Tag::NONE:
                return py::none();
            case Tag::PYOBJ:
                return py::reinterpret_borrow<py::object>(data.obj);
            case Tag::UNINIT:
                throw py::value_error("attempted to convert uninitialized SpaceLang Value");
        }
        throw py::type_error("invalid SpaceLang Value tag");
    }

    bool truthy() const {
        switch (tag) {
            case Tag::INT:
                return data.i != 0;
            case Tag::FLOAT:
                return data.f != 0.0;
            case Tag::BOOL:
                return data.b;
            case Tag::NONE:
                return false;
            case Tag::PYOBJ: {
                const int result = PyObject_IsTrue(data.obj);
                if (result < 0) {
                    throw py::error_already_set();
                }
                return result != 0;
            }
            case Tag::UNINIT:
                throw py::value_error("attempted truthiness test on uninitialized SpaceLang Value");
        }
        return false;
    }
};

static_assert(sizeof(Value) == 16, "Value must remain 16 bytes");

}  // namespace spacelang
