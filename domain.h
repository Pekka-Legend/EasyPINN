#pragma once
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <sstream>
#include <iomanip>
#include <stdexcept>
#include <cstdint>
#include "matrix.h"
#include "network.h"
#include "textui.h"
#include "math.h"


//Stores the information for an individual axis
struct AxisBound
{
    double min;
    double max;
    int steps;
};

//Helper for generating points for the network to train and test on
class Domain
{
private:
    int numInputs;
    std::vector<AxisBound> axes;
    mutable std::mt19937 rng;
public:
    Domain(int dim) : numInputs(dim), axes(dim), rng(std::random_device{}()) {};

    void setSeed(uint64_t seed)
    {
        rng.seed(static_cast<std::mt19937::result_type>(seed));
    }
    std::mt19937& getRng() const
    {
        return rng;
    }
    void setAxis(int dimIndex, double minV, double maxV, int numSteps)
    {
        axes[dimIndex] = {minV, maxV, numSteps};
    }
    //Creates a uniformly spaced domain Matrix from the AxisBound structs found in the "axes" variable
    Matrix generateGrid() const
    {
       int totalPoints = 1;
       for (int i = 0; i < numInputs; i++) {
           totalPoints *= axes[i].steps;
       }
       
       std::vector<double> gridData(numInputs * totalPoints);
       std::vector<int> indices(numInputs, 0);
       for (int p = 0; p < totalPoints; p++)
       {
           for (int dim = 0; dim < numInputs; dim++)
           {
               double stepSize = (axes[dim].steps > 1) ? (axes[dim].max - axes[dim].min) / (axes[dim].steps - 1)
               : 0.0;
               double val = axes[dim].min + indices[dim] * stepSize;
               gridData[dim * totalPoints + p] = val;
           }
           for (int dim = numInputs - 1; dim >= 0; dim--)
           {
               indices[dim]++;
               if (indices[dim] < axes[dim].steps) break;
               indices[dim] = 0;
           }
       }
       return Matrix(gridData, numInputs, totalPoints);
    }

    Matrix generateRandom(int numPoints) const
    {
        std::vector<double> outMat(numInputs * numPoints);
        for (int dim = 0; dim < numInputs; dim++)
        {
            std::uniform_real_distribution<double> dis(axes[dim].min, axes[dim].max);
            for (int p = 0; p < numPoints; p++)
            {
                outMat[dim * numPoints + p] = dis(rng);
            }
        }
        return Matrix(std::move(outMat), numInputs, numPoints);
    }
    Matrix generateRARGrid(Network& network, const ProblemConfig& config, int numPoints) const
    {
        int candidateCount = std::max(numPoints * config.rarCandidateMultiplier, config.rarMinCandidates);
        Matrix testMat = generateRandom(candidateCount);
        return network.chooseRARPoints(testMat, config, inputDiagonal(), s(), &rng);
    }
    int getNumInputs() const
    {
       return numInputs;
    }
    Matrix inputDiagonal() const
    {
        int n = numInputs;
        std::vector<double> diagonal(n*n, 0);
        for (int i = 0; i < n; i++)
        {
            double span = axes[i].max - axes[i].min;
            diagonal[i * (n + 1)] = (std::abs(span) < 1e-12) ? 0.0 : (2.0 / span);
        }
        Matrix diagonalMatrix = Matrix(diagonal, n, n);

        return diagonalMatrix;
    }
    Matrix s() const
    {
        int n = numInputs;
        std::vector<double> s(n*1, 0);
        for (int i = 0; i < n; i++)
        {
            double span = axes[i].max - axes[i].min;
            s[i] = (std::abs(span) < 1e-12) ? 0.0 : (-(axes[i].min + axes[i].max) / span);
        }
        Matrix sMatrix = Matrix(s, n, 1);

        return sMatrix;
    }
};

//Deprecated method that allows the user to specify axis domains from within main.cpp
Domain setupUserDomain(int numInputs)
{
    Domain domain(numInputs);

    bool uniform = YesNoPrompt("Use same domain bounds for all " + std::to_string(numInputs) + " dimensions?");

    if (uniform)
    {
        double minVal = std::stod(Prompt("Global Domain Min:"));
        double maxVal = std::stod(Prompt("Global Domain Max:"));
        int steps = std::stoi(Prompt("Steps per dimension:"));
        for (int i = 0; i < numInputs; i++)
        {
            domain.setAxis(i, minVal, maxVal, steps);
        }
    }
    else
    {
        for (int i = 0; i < numInputs; i++)
        {
            ClearScreen();
            std::cout << "--- Axis " << (i+1) << " Setup ---\n";
            double minVal = std::stod(Prompt("Axis " + std::to_string(i + 1) + " Min:"));
            double maxVal = std::stod(Prompt("Axis " + std::to_string(i + 1) + " Max:"));
            int steps = std::stod(Prompt("Axis " + std::to_string(i + 1) + " Steps:"));

            domain.setAxis(i, minVal, maxVal, steps);
        }
    }

    return domain;
}

//Holds key information about the network's status during testing
struct EvaluationMetrics
{
    int totalBoundaryPoints = 0;
    double boundaryMSE = 0.0;
    double boundaryMaxError = 0.0;

    int totalPhysicsPoints = 0;
    double physicsMSE = 0.0;
    double physicsMaxError = 0.0;

    double totalMSE = 0;
};

//Tests the network
EvaluationMetrics Evaluate(Network& network, const std::vector<BoundaryBatch>& boundaryBatches, const Domain& domain, const ProblemConfig& config)
{
    EvaluationMetrics metrics;
    double totalMSE = 0;
    double boundaryMSE = 0;
    double boundaryMaxError = 0;
    double totalBoundaryPoints = 0;
    for (auto& batch : boundaryBatches)
    {
        InitializeTape();
        network.PrepareForBatch();
        int startIdx = tape.size();

        Value batchedInputs = registerParam(batch.inputs);
        Value batchedTargets = registerParam(batch.targets);
        int batchSize = batch.inputs.getSize();

        Value currentVal = network.forwardConstrained(batchedInputs, domain.inputDiagonal(), domain.s());
        Value pred = currentVal;
        Value xVal = batchedInputs;
        for (int i = 0; i < batch.derivativeOrder; i++)
        {
            backwardfull(pred.index.getIndex(), startIdx - 1);
            pred = tape[xVal.index.getIndex()].gradient;
        }
        const Matrix& predMat = tape[pred.index.getIndex()].data;
        const Matrix& targetMat = tape[batchedTargets.index.getIndex()].data;
        for (int i = 0; i < batch.inputs.getColumns(); i++)
        {
            double prediction = predMat.getAt(0, i);
            double target = targetMat.getAt(0, i);
            double error = std::abs(prediction - target);
            boundaryMSE += error * error;
            if (error > boundaryMaxError) boundaryMaxError = error;
        }
        totalBoundaryPoints += batch.inputs.getColumns();
    }

    if (totalBoundaryPoints > 0)
    {
        boundaryMSE /= totalBoundaryPoints;
        metrics.totalBoundaryPoints = totalBoundaryPoints;
        metrics.boundaryMSE = boundaryMSE;
        metrics.boundaryMaxError = boundaryMaxError;
    }
    Matrix gridInputs = (domain.getNumInputs() >= 4) ? domain.generateRandom(10000) : domain.generateGrid();
    int totalPhysicsPoints = gridInputs.getColumns();

    InitializeTape();
    network.PrepareForBatch();

    Value inputVal = registerParam(gridInputs);
    environment["__input_tensor"] = inputVal;

    for (const auto& [paramName, value] : network.getTrainableParamValues())
    {
        environment[paramName] = CreateConstant(value);
    }

    for (size_t i = 0; i < config.inputNames.size(); ++i)
    {
        environment["__axis_" + config.inputNames[i]] = static_cast<int>(i);
        environment[config.inputNames[i]] = extractPartial(inputVal, static_cast<int>(i));
    }

    Value currentVal = network.forwardConstrained(inputVal, domain.inputDiagonal(), domain.s());
    
    if (!config.outputNames.empty())
	{
		int numOutputs = tape[currentVal.index.getIndex()].data.getRows();
		if (numOutputs != config.outputNames.size())
		{
			throw std::runtime_error("Network output count does not match declared output functions");
		}
		for (int i = 0; i < numOutputs; i++)
		{
			environment[config.outputNames[i]] = currentVal.extract_row(i);
		}
        for (const auto& field : config.vectorFields)
		{
			environment[field.name] = BuildVectorField(currentVal, field.components, config.outputNames);
            vectorFieldAxes[field.name] = field.axes;
        }
	}
    if (!config.equationAsts.empty())
    {
        Value combinedResidual = CreateConstant(0.0);
        for (const auto& equation : config.equationAsts)
        {
            Value residual = std::get<Value>(equation->evaluate());
            Value pointSqError = residual.pow(2.0).sum_rows(); // collapses [rows x N] -> [1 x N]
            combinedResidual = combinedResidual + pointSqError;
        }
        combinedResidual = combinedResidual.pow(0.5);

        const Matrix& resMat = tape[combinedResidual.index.getIndex()].data;

        double sumPhysicsSqError = 0.0;
        double maxPhysicsError = 0.0;

        for (int p = 0; p < totalPhysicsPoints; p++)
        {
            double err = std::abs(resMat.getAt(0, p));
            sumPhysicsSqError += err * err;
            if (err > maxPhysicsError) maxPhysicsError = err;
        }

        metrics.totalPhysicsPoints = totalPhysicsPoints;
        metrics.physicsMSE = sumPhysicsSqError / totalPhysicsPoints;
        metrics.physicsMaxError = maxPhysicsError;
    }

    std::cout << "\n================ Post-Training Evaluation ================\n";
    std::cout << "Boundary Conditions:\n";
    std::cout << "  - Evaluated Points : " << metrics.totalBoundaryPoints << "\n";
    std::cout << "  - Boundary MSE     : " << metrics.boundaryMSE << "\n";
    std::cout << "  - Boundary Max Err : " << metrics.boundaryMaxError << "\n";
    std::cout << "----------------------------------------------------------\n";
    std::cout << "Physics (PDE Residuals):\n";
    std::cout << "  - Evaluated Points : " << metrics.totalPhysicsPoints << "\n";
    std::cout << "  - Physics MSE      : " << metrics.physicsMSE << "\n";
    std::cout << "  - Physics Max Err  : " << metrics.physicsMaxError << "\n";
    std::cout << "==========================================================\n\n";
    return metrics;
}

struct GraphData
{
    Matrix inputs;
    Matrix outputs;

    Matrix gradient;
    Matrix hessian;
    Matrix laplacian;
    
    Matrix divergence;
    Matrix curl;
};

struct GraphOptions
{
    bool gradient = false;
    bool hessian = false;
    bool laplacian = false;
    bool divergence = false;
    bool curl = false;
};
GraphData EvaluateGraph(Network& network, const Domain& domain, const ProblemConfig& config, const GraphOptions& options, const Matrix* customPoints = nullptr)
{
    GraphData graph;
    Matrix gridInputs = (customPoints != nullptr) ? *customPoints : ((domain.getNumInputs() >= 4) ? domain.generateRandom(10000) : domain.generateGrid());
    
    int numInputs = gridInputs.getRows();
    int numPoints = gridInputs.getColumns();

    InitializeTape();
    network.PrepareForBatch();

    Value inputVal = registerParam(gridInputs);
    environment["__input_tensor"] = inputVal;

    for (const auto& [paramName, value] : network.getTrainableParamValues())
    {
        environment[paramName] = CreateConstant(value);
    }

    for (size_t i = 0; i < config.inputNames.size(); ++i)
    {
        environment["__axis_" + config.inputNames[i]] = static_cast<int>(i);
        environment[config.inputNames[i]] = extractPartial(inputVal, static_cast<int>(i));
    }

    Value currentVal = network.forwardConstrained(inputVal, domain.inputDiagonal(), domain.s());
    Value outVal = currentVal;
    const Matrix& outmat = tape[currentVal.index.getIndex()].data;
    graph.inputs = gridInputs;
    graph.outputs = outmat;

    int numOutputs = tape[currentVal.index.getIndex()].data.getRows();

    if (numOutputs != config.outputNames.size())
    {
        throw std::runtime_error("Network output count does not match declared functions.");
    }
    for (int i = 0; i < numOutputs; i++)
    {
        environment[config.outputNames[i]] = currentVal.extract_row(i);
    }

    for (const auto& field : config.vectorFields)
    {
        environment[field.name] = BuildVectorField(currentVal, field.components, config.outputNames);
        vectorFieldAxes[field.name] = field.axes;
    }

    std::vector<double> gradientData;
    std::vector<double> hessianData;
    std::vector<double> laplacianData;

    for (int outputIdx = 0; outputIdx < numOutputs; outputIdx++)
    {
        Value output = currentVal.extract_row(outputIdx);

        if (options.gradient || options.hessian || options.laplacian || options.divergence || options.curl)
        {
            Value grad = gradient(output, inputVal);

            const Matrix& gradMat = tape[grad.index.getIndex()].data;
            if (options.gradient)
            {
                const auto& data = gradMat.getMatrixData();

                gradientData.insert(gradientData.end(), data.begin(), data.end());
            }
            if (options.hessian)
            {
                for (int i = 0; i < numInputs; i++)
                {
                    Value firstPartial = grad.extract_row(i);

                    Value secondGradient = gradient(firstPartial, inputVal);

                    const Matrix& secondMat = tape[secondGradient.index.getIndex()].data;

                    const auto& data = secondMat.getMatrixData();

                    hessianData.insert(hessianData.end(), data.begin(), data.end());
                }
            }
            if (options.hessian)
            {
                const int hessianStart = static_cast<int>(hessianData.size()) - numInputs * numInputs * numPoints;

                for (int p = 0; p < numPoints; p++)
                {
                    double lap = 0.0;

                    for (int i = 0; i < numInputs; i++)
                    {
                        int row = i * numInputs + i;

                        lap += hessianData[hessianStart + row * numPoints + p];
                    }
                    laplacianData.push_back(lap);
                }
            }
            else if (options.laplacian)
            {
                Value lap = laplacian(output, inputVal);

                const auto& data = tape[lap.index.getIndex()].data.getMatrixData();
                laplacianData.insert(laplacianData.end(), data.begin(), data.end());
            }
        }
    }

    if (options.gradient)
    {
        graph.gradient = Matrix(std::move(gradientData), numOutputs * numInputs, numPoints);
    }
    if (options.hessian)
    {
        graph.hessian = Matrix(std::move(hessianData), numOutputs * numInputs * numInputs, numPoints);
    }
    if (options.laplacian)
    {
        graph.laplacian = Matrix(std::move(laplacianData), numOutputs, numPoints);
    }

    if (options.curl || options.divergence)
    {
        std::vector<double> divergenceData;
        std::vector<double> curlData;
        for (const auto& field : config.vectorFields)
        {
            if (field.components.size() != field.axes.size())
            {
                throw std::runtime_error("Vector field must have one axis per component.");
            }

            std::vector<Value> componentGradients;

            for (const auto& componentName : field.components)
            {
                auto it = std::find(config.outputNames.begin(), config.outputNames.end(), componentName);
                if (it == config.outputNames.end())
                {
                    throw std::runtime_error("Unkown vector field component: " + componentName);
                }
                int outputIdx = static_cast<int>(std::distance(config.outputNames.begin(), it));
                Value component = currentVal.extract_row(outputIdx);

                componentGradients.push_back(gradient(component, inputVal));
            }

            Value div = CreateConstant(0.0);
            for (size_t i = 0; i < componentGradients.size(); i++)
            {
                int axis = field.axes[i];

                if (axis < 0 || axis >= numInputs)
                {
                    throw std::runtime_error("Invalid vector field axis.");
                }

                Value partial = extractPartial(componentGradients[i], axis);

                div = div + partial;
            }
            const auto& divValues = tape[div.index.getIndex()].data.getMatrixData();

            divergenceData.insert(divergenceData.end(), divValues.begin(), divValues.end());

            if (componentGradients.size() == 2)
            {
                Value curlZ = extractPartial(componentGradients[1], field.axes[0]) - extractPartial(componentGradients[0], field.axes[1]);

                const auto& curlValues = tape[curlZ.index.getIndex()].data.getMatrixData();

                curlData.insert(curlData.end(), curlValues.begin(), curlValues.end());
            }
            else if (componentGradients.size() == 3)
            {
                int x = field.axes[0];
                int y = field.axes[1];
                int z = field.axes[2];

                Value curlX = extractPartial(componentGradients[2], y) - extractPartial(componentGradients[1], z);
                Value curlY = extractPartial(componentGradients[0], z) - extractPartial(componentGradients[2], x);
                Value curlZ = extractPartial(componentGradients[1], x) - extractPartial(componentGradients[0], y);

                for (Value component : {curlX, curlY, curlZ})
                {
                    const auto& values = tape[component.index.getIndex()].data.getMatrixData();

                    curlData.insert(curlData.end(), values.begin(), values.end());
                }
            }
        }

        if (!config.vectorFields.empty())
        {
            graph.divergence = Matrix(std::move(divergenceData), static_cast<int>(config.vectorFields.size()), numPoints);

            int curlRows = 0;
            for (const auto& field : config.vectorFields)
            {
                if (field.components.size() == 2)
                    curlRows += 1;
                else if (field.components.size() == 3)
                    curlRows += 3;
                else
                    throw std::runtime_error("Curl requires a 2D or 3D vector field.");
            }
            graph.curl = Matrix(std::move(curlData), curlRows, numPoints);
        }
    }

    return graph;
}

struct QuantityInfo
{
    std::string name;
    std::string type;
    int columnStart;
    int columnCount;
    std::vector<std::string> labels;
    std::vector<int> axes;
};

void printGraphJSON(const GraphData& graph, const ProblemConfig& config)
{
    int numInputs = graph.inputs.getRows();
    int numOutputs = graph.outputs.getRows();
    int numPoints = graph.inputs.getColumns();

    Matrix combined = Transpose(graph.inputs);

    int nextColumn = numInputs;

    std::vector<QuantityInfo> quantities;

    auto addQuantity = [&](const Matrix& source, const std::vector<int>& rows, const std::string& name, const std::string& type, const std::vector<std::string>& labels, const std::vector<int>& axes)
    {
        std::vector<double> data;
        data.reserve(rows.size() * numPoints);

        const auto& sourceData = source.getMatrixData();

        for (int row : rows)
        {
            if (row < 0 || row >= source.getRows())
                throw std::runtime_error("Invalid graph quantity row.");

            for (int p = 0; p < numPoints; p++)
            {
                data.push_back(sourceData[row * numPoints + p]);
            }
        }

        Matrix block(std::move(data), static_cast<int>(rows.size()), numPoints);

        combined = Augment(combined, Transpose(block));

        quantities.push_back({name, type, nextColumn, static_cast<int>(rows.size()), labels, axes});

        nextColumn += static_cast<int>(rows.size());
    };

    for (int i = 0; i < numOutputs; i++)
    {
        addQuantity(graph.outputs, {i}, config.outputNames[i], "scalar", {config.outputNames[i]}, {});
    }

    for (const auto& field : config.vectorFields)
    {
        std::vector<int> componentRows;
        for (const auto& component : field.components)
        {
            auto it = std::find(config.outputNames.begin(), config.outputNames.end(), component);
            if (it == config.outputNames.end())
            {
                throw std::runtime_error("Unknown vector field component.");
            }

            componentRows.push_back(static_cast<int>(std::distance(config.outputNames.begin(), it)));
        }

        addQuantity(graph.outputs, componentRows, field.name, "vector", field.components, field.axes);
    }

    if (graph.gradient.getRows() > 0)
    {
        for (int output = 0; output < numOutputs; output++)
        {
            std::vector<int> rows;
            std::vector<std::string> labels;
            std::vector<int> axes;

            for (int i = 0; i < numInputs; i++)
            {
                rows.push_back(output * numInputs + i);
                labels.push_back("d" + config.outputNames[output] + "_d" + config.inputNames[i]);
                axes.push_back(i);
            }

            std::string type = (numInputs == 2 || numInputs == 3) ? "vector" : "scalar";

            if (numInputs == 1)
            {
                addQuantity(graph.gradient, rows, labels[0], type, labels, axes);
            }
            else
            {
                addQuantity(graph.gradient, rows, "gradient_" + config.outputNames[output], type, labels, axes);

                for (int i = 0; i < numInputs; i++)
                {
                    addQuantity(graph.gradient, {rows[i]}, labels[i], "scalar", {labels[i]}, {});
                }
            }
        }
    }

    if (graph.hessian.getRows() > 0)
    {
        for (int output = 0; output < numOutputs; output++)
        {
            for (int i = 0; i < numInputs; i++)
            {
                for (int j = 0; j < numInputs; j++)
                {
                    int row = output * numInputs * numInputs + i * numInputs + j;

                    std::string name = "d2" + config.outputNames[output] + "_d" + config.inputNames[i] + "d" + config.inputNames[j];

                    addQuantity(graph.hessian, {row}, name, "scalar", {name}, {});
                }
            }
        }
    }

    if (graph.laplacian.getRows() > 0)
    {
        for (int output = 0; output < numOutputs; output++)
        {
            std::string name = "laplacian_" + config.outputNames[output];

            addQuantity(graph.laplacian, {output}, name, "scalar", {name}, {});
        }
    }

    if (graph.divergence.getRows() > 0)
    {
        for (size_t i = 0; i < config.vectorFields.size(); i++)
        {
            std::string name = "divergence_" + config.vectorFields[i].name;

            addQuantity(graph.divergence, {static_cast<int>(i)}, name, "scalar", {name}, {});
        }
    }

    if (graph.curl.getRows() > 0)
    {
        int curlRow = 0;
        for (const auto& field : config.vectorFields)
        {
            if (field.components.size() == 2)
            {
                std::string name = "curl_" + field.name;

                addQuantity(graph.curl, {curlRow}, name, "scalar", {name}, {});

                curlRow++;
            }
            else if (field.components.size() == 3)
            {
                std::vector<std::string> labels = {"curl_x", "curl_y", "curl_z"};

                addQuantity(graph.curl, {curlRow, curlRow + 1, curlRow + 2}, "curl_" + field.name, "vector", labels, field.axes);

                curlRow+=3;
            }
        }
    }


    std::ostringstream json;
    json << std::setprecision(17);

    json << "{\"type\":\"matrix\",";
    json << "\"name\":\"graph\",";
    json << "\"rows\":" << combined.getRows() << ",";
    json << "\"cols\":" << combined.getColumns() << ",";
    json << "\"num_inputs\":" << numInputs << ",";
    json << "\"num_outputs\":" << numOutputs << ",";

    json << "\"input_names\":[";
    for (size_t i = 0; i < config.inputNames.size(); i++)
    {
        if (i > 0) json << ",";
        json << "\"" << EscapeJSON(config.inputNames[i]) << "\"";
    }
    json << "],";

    json << "\"output_names\":[";
    for (size_t i = 0; i < config.outputNames.size(); i++)
    {
        if (i > 0) json << ",";
        json << "\"" << EscapeJSON(config.outputNames[i]) << "\"";
    }
    json << "],";

    json << "\"quantities\":[";
    for (size_t i = 0; i < quantities.size(); i++)
    {
        const auto& q = quantities[i];
        if (i > 0) json << ",";

        json << "{";
        json << "\"name\":\"" << EscapeJSON(q.name) << "\",";
        json << "\"type\":\"" << q.type << "\",";
        json << "\"column_start\":" << q.columnStart << ",";
        json << "\"column_count\":" << q.columnCount << ",";

        json << "\"labels\":[";

        for (size_t j = 0; j < q.labels.size(); j++)
        {
            if (j > 0) json << ",";
            json << "\"" << EscapeJSON(q.labels[j]) << "\"";
        }

        json << "],";
        json << "\"axes\":[";

        for (size_t j = 0; j < q.axes.size(); j++)
        {
            if (j > 0) json << ",";
            json << q.axes[j];
        }

        json << "]";
        json << "}";
    }

    json << "],";

    json << "\"data\":[";

    const auto& data = combined.getMatrixData();

    for (size_t i = 0; i < data.size(); i++)
    {
        if (i > 0) json << ",";
        json << data[i];
    }

    json << "]}\n";

    std::cout << json.str() << std::flush;
}

void TestNetwork(Network& network, const Domain& domain, const ProblemConfig& config, bool includeHessian, bool includeLaplacian)
{
    GraphOptions options;
    options.gradient = true;
    options.hessian = includeHessian;
    options.laplacian = includeLaplacian;
    options.divergence = true;
    options.curl = true;
    GraphData graph = EvaluateGraph(network, domain, config, options);
    printGraphJSON(graph, config);
}