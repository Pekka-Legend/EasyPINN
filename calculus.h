#pragma once
#include "differential.h"
#include "matrix.h"
#include "math+.h"

Value BuildZeroPaddedVectorField(const std::vector<Value>& components, const std::vector<int>& targetAxis, int totalInputs)
{
    Value fullVectorField = CreateConstant(0.0);
    for (size_t i = 0; i < components.size(); i++)
    {
        Value paddedRow = components[i].insert_row(totalInputs, targetAxis[i]);
        fullVectorField = fullVectorField + paddedRow;
    }
    return fullVectorField;
}

Value divergence(Value function, Value input, const std::vector<int>& axes)
{
    int numInputs = tape[input.index.getIndex()].data.getRows();
    if (tape[function.index.getIndex()].data.getRows() != axes.size())
    {
        throw std::runtime_error("Divergence requires one input axis per vector component.");
    }
    Value div = CreateConstant(0.0);
    
    for (int i = 0; i < axes.size(); i++)
    {
        int axis = axes[i];

        if (axis < 0 || axis >= numInputs)
        {
            throw std::runtime_error("Invalid divergence axis.");
        }
        Value component = function.extract_row(i);

        backwardfull(component.index.getIndex(), input.index.getIndex() - 1);

        Value derivative = tape[input.index.getIndex()].gradient;

        Value partial = extractPartial(derivative, axis);

        div = div + partial;
    }

    return div;
}

Value laplacian(Value function, Value input)
{
    int numRows = tape[function.index.getIndex()].data.getRows();

    if (numRows != 1)
    {
        throw std::runtime_error("Laplacian expects a scalar function, but received " + std::to_string(numRows) + " output rows.");
    }
    backwardfull(function.index.getIndex(), input.index.getIndex() - 1);
    Value grad = tape[input.index.getIndex()].gradient;

    int numInputs = tape[input.index.getIndex()].data.getRows();
    std::vector<int> axes;
    for (int i = 0; i < numInputs; i++)
    {
        axes.push_back(i);
    }
    return divergence(grad, input, axes);
}
Value gradient(Value function, Value input)
{
    int numRows = tape[function.index.getIndex()].data.getRows();

    if (numRows != 1)
    {
        throw std::runtime_error("Gradient expects a scalar function, but received " + std::to_string(numRows) + " output rows.");
    }
    backwardfull(function.index.getIndex(), input.index.getIndex() - 1);
    Value grad = tape[input.index.getIndex()].gradient;
    return grad;
}

Value curl(Value function, Value input, const std::vector<int>&axes)
{
    int numComponents = tape[function.index.getIndex()].data.getRows();
    int numInputs = tape[input.index.getIndex()].data.getRows();

    if (numComponents != static_cast<int>(axes.size()))
    {
        throw std::runtime_error("Curl requires one input per axis vector component.");
    }
    if (numComponents != 2 && numComponents != 3)
    {
        throw std::runtime_error("Curl is only defined for 2D or 3D vector fields.");
    }

    std::vector<Value> grads;
    grads.reserve(numComponents);
    for (int i = 0; i < numComponents; i++)
    {
        int axis = axes[i];
        if (axis < 0 || axis >= numInputs)
        {
            throw std::runtime_error("Invalid curl axis.");
        }
        Value component = function.extract_row(i);
        backwardfull(component.index.getIndex(), input.index.getIndex() - 1);
        grads.push_back(tape[input.index.getIndex()].gradient);
    }

    if (numComponents == 2)
    {
        return extractPartial(grads[1], axes[0]) - extractPartial(grads[0], axes[1]);
    }

    int x = axes[0], y = axes[1], z = axes[2];
    Value curlX = extractPartial(grads[2], y) - extractPartial(grads[1], z);
    Value curlY = extractPartial(grads[0], z) - extractPartial(grads[2], x);
    Value curlZ = extractPartial(grads[1], x) - extractPartial(grads[0], y);

    return curlX.insert_row(3, 0) + curlY.insert_row(3, 1) + curlZ.insert_row(3, 2);
}