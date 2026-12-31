#pragma once

#include <vector>
#include <cmath>
#include <fstream>
#include <sstream>
#include <cctype>
#include <algorithm>
#include <chrono>
#include <limits>
#include <random>
#include "layer.h"
#include "matrix.h"
#include "math+.h"
#include "parser.h"
#include "calculus.h"
#include <string>
#include <iomanip>
#include <cstdint>
#include <unordered_map>
#include "files.h"

struct GraphCache
{
	bool isCompiled = false;
	int compiledTapeSize = 0;
	int lossNodeIndex = -1;
	int minTrainableNodeIdx = 3;
	std::vector<int> weightNodeIndices;
	std::vector<int> biasNodeIndices;
	int inputNodeIndex = -1;
	int boundaryLossNodeIdx = -1;
	int physicsLossNodeIdx = -1;
	int densityNodeIdx = -1;
	int lambdaNodeIdx = -1;
	int pdeScaleNodeIdx = -1;
	int dataScaleNodeIdx = -1;
	int dataLossRawNodeIdx = -1;

	std::vector<int> equationLossNodeIndices;
	std::vector<int> equationWeightNodeIndices;
	std::vector<int> dataLossNodeIndices;
	std::vector<int> dataWeightNodeIndices;

	std::vector<Matrix> grads;
	std::vector<uint8_t> hasGrad;
	std::vector<uint8_t> isLive;

	RowMajorMatrix scratch;
};

std::string EscapeJSON(const std::string& str)
{
    std::string result;
    for (char c : str)
    {
        if (c == '"' || c == '\\')
        {
            result += '\\';
        }
        if (c == '\n')
            result += "\\n";
        else
            result += c;
    }
    return result;
}


Value BuildVectorField(const Value& currentVal, const std::vector<std::string>& components, const std::vector<std::string>& outputNames)
{
	std::vector<int> indices;

	for (const auto& component : components)
	{
		auto it = std::find(outputNames.begin(), outputNames.end(), component);
		if (it == outputNames.end())
		{
			throw std::runtime_error("Unknown vector field component: " + component);
		}

		indices.push_back(std::distance(outputNames.begin(), it));
	}

	return currentVal.select_rows(indices);
}

struct Subnetwork
{
    std::string name;
    std::vector<std::string> argNames;
    std::vector<std::pair<double, double>> inputBounds;
    std::vector<Layer> layers;
    Matrix inputDiagonal;
    Matrix s;

    // Persistent indices on the compiled training tape
    std::vector<int> weightNodeIndices;
    std::vector<int> biasNodeIndices;
    int diagNodeIdx = -1;
    int sNodeIdx = -1;

    void PrepareForBatch()
    {
        weightNodeIndices.clear();
        biasNodeIndices.clear();
        diagNodeIdx = registerParam(inputDiagonal).index.getIndex();
        sNodeIdx = registerParam(s).index.getIndex();
        for (auto& l : layers)
        {
            l.PrepareForBatch();
            weightNodeIndices.push_back(l.getWeightsNodeIndex());
            biasNodeIndices.push_back(l.getBiasesNodeIndex());
        }
    }

    Value forwardCompiled(const std::vector<Value>& args)
    {
        if (static_cast<int>(args.size()) != inputDiagonal.getRows())
            throw std::runtime_error("Subnetwork '" + name + "' received wrong argument count.");
        Value stacked = args[0];
        for (size_t i = 1; i < args.size(); ++i)
            stacked = stacked.concat_rows(args[i]);
        Value x = Value(diagNodeIdx).matmul(stacked) + Value(sNodeIdx);
        for (auto& l : layers) x = l.forward(x);
        return x;
    }

    // Used outside the compiled training graph (RAR, post-training sweep, --eval)
    // so we never overwrite compiled node indices.
    Value forwardFresh(const std::vector<Value>& args) const
    {
        if (static_cast<int>(args.size()) != inputDiagonal.getRows())
            throw std::runtime_error("Subnetwork '" + name + "' received wrong argument count.");
        Value stacked = args[0];
        for (size_t i = 1; i < args.size(); ++i)
            stacked = stacked.concat_rows(args[i]);
        Value x = registerParam(inputDiagonal).matmul(stacked) + registerParam(s);
        for (const auto& l : layers)
        {
            Value pre = registerParam(l.getWeights()).matmul(x) + registerParam(l.getBiases());
            if (l.getActivationMode() == 1)      x = (pre * l.getOmega0()).sin();
            else if (l.getActivationMode() == 2) x = pre.tanh();
            else                                 x = pre;
        }
        return x;
    }
};

class Network
{
private:
	std::vector<Layer> layers;
	double currentBoundaryLoss = 0;
	double currentPhysicsLoss = 0;

	double lambda = 1.0;
	double alpha_lambda = 0.1;

	//static tape tracking indices
	int collocationInputNodeIdx = -1;
	std::vector<int> layerWeightNodeIndices;
	std::vector<int> layerBiasNodeIndices;
	std::vector<int> boundaryInputNodeIndices;
	std::vector<int> boundaryTargetNodeIndices;

	std::unordered_map<std::string, int> trainableParamNodeIndices;
	std::unordered_map<std::string, double> trainableParamValues;
	std::unordered_map<std::string, double> trainableParamMomentum;
	std::unordered_map<std::string, double> trainableParamVariance;

	BoundaryConnection boundaryConnection;
	bool hasBoundaryConnection = false;

	double currentLearningRate = 0.0;
	std::vector<double> equationWeights;
	std::unordered_map<std::string, double> trainableParamGradRms;

	GraphCache graphCache;

	std::vector<BoundaryBatch> dataBatches;
	std::vector<double> dataWeights;

	std::vector<Subnetwork> subnetworks;

	double adaptiveDataWeight = 1.0;

	bool hasLoadedAdaptiveWeight = false;

	void runBackwardPass(int lossNodeIdx)
	{
		std::fill(graphCache.hasGrad.begin(), graphCache.hasGrad.end(), 0);

		graphCache.grads[lossNodeIdx].mat(0, 0) = 1.0;
		graphCache.hasGrad[lossNodeIdx] = 1;
		for (int i = lossNodeIdx; i >= graphCache.minTrainableNodeIdx; --i)
		{
			if (graphCache.isLive[i]) numericBackwardStep(i);
		}
	}

	void updateEquationLossWeights(const ProblemConfig& config)
	{
	    auto computeNetGradNorm = [&]() -> double
	    {
	        double sqSum = 0.0;
	        for (size_t i = 0; i < layers.size(); ++i)
	        {
	            int wIdx = layerWeightNodeIndices[i];
	            int bIdx = layerBiasNodeIndices[i];
	            if (graphCache.hasGrad[wIdx]) sqSum += graphCache.grads[wIdx].mat.squaredNorm();
	            if (graphCache.hasGrad[bIdx]) sqSum += graphCache.grads[bIdx].mat.squaredNorm();
	        }
	        for (const auto& sub : subnetworks)
	        {
	            for (size_t i = 0; i < sub.layers.size(); ++i)
	            {
	                int wIdx = sub.weightNodeIndices[i];
	                int bIdx = sub.biasNodeIndices[i];
	                if (graphCache.hasGrad[wIdx]) sqSum += graphCache.grads[wIdx].mat.squaredNorm();
	                if (graphCache.hasGrad[bIdx]) sqSum += graphCache.grads[bIdx].mat.squaredNorm();
	            }
	        }
	        return std::sqrt(sqSum);
	    };

	    auto rebalanceGroup = [&](const std::vector<int>& lossNodes,
	                              const std::vector<int>& weightNodes,
	                              std::vector<double>& weights)
	    {
	        const size_t n = lossNodes.size();
	        if (n <= 1) return;
	        std::vector<double> gradNorms(n, 0.0);
	        double sumLog = 0.0;
	        int activeCount = 0;
	        for (size_t k = 0; k < n; ++k)
	        {
	            runBackwardPass(lossNodes[k]);
	            double norm = computeNetGradNorm();
	            if (std::isfinite(norm) && norm > 1e-14)
	            {
	                gradNorms[k] = norm;
	                sumLog += std::log(norm);
	                activeCount++;
	            }
	        }
	        if (activeCount <= 1) return;

	        const double geoMean = std::exp(sumLog / static_cast<double>(activeCount));
	        std::vector<double> targetWeights(n, 0.0);
	        double targetSum = 0.0, activeWeightSum = 0.0;
	        for (size_t k = 0; k < n; ++k)
	        {
	            if (gradNorms[k] > 1e-14)
	            {
	                targetWeights[k] = std::clamp(geoMean / gradNorms[k], 1e-3, 1e3);
	                targetSum += targetWeights[k];
	                activeWeightSum += weights[k];
	            }
	        }
	        if (targetSum <= 1e-14) return;
	        const double normScale = activeWeightSum / targetSum;
	        for (size_t k = 0; k < n; ++k)
	        {
	            if (gradNorms[k] > 1e-14)
	                weights[k] = 0.6 * weights[k] + 0.4 * (targetWeights[k] * normScale);
	            tape[weightNodes[k]].data.setMatrix({weights[k]}, 1, 1);
	        }
	    };

	    if (config.rebalanceEquations)
	    {
	        rebalanceGroup(graphCache.equationLossNodeIndices, graphCache.equationWeightNodeIndices, equationWeights);
	    }
	    rebalanceGroup(graphCache.dataLossNodeIndices, graphCache.dataWeightNodeIndices, dataWeights);

	    if (!dataBatches.empty() && graphCache.physicsLossNodeIdx >= 0 && graphCache.dataLossRawNodeIdx >= 0)
	    {
	        if (config.adaptiveDataWeight)
	        {
	            runBackwardPass(graphCache.physicsLossNodeIdx);
	            double pdeGradNorm = computeNetGradNorm();
	            runBackwardPass(graphCache.dataLossRawNodeIdx);
	            double dataGradNorm = computeNetGradNorm();

	            if (std::isfinite(pdeGradNorm) && std::isfinite(dataGradNorm) &&
	                pdeGradNorm > 1e-12 && dataGradNorm > 1e-12)
	            {
	                double pdeScale = tape[graphCache.pdeScaleNodeIdx].data.getAt(0, 0);
	                double targetLambda = std::clamp(config.dataWeight * (pdeScale * pdeGradNorm / dataGradNorm), 1e-2, 1e4);
	                adaptiveDataWeight = 0.8 * adaptiveDataWeight + 0.2 * targetLambda;
	                tape[graphCache.dataScaleNodeIdx].data.setMatrix({adaptiveDataWeight}, 1, 1);
	            }
	        }
	        else
	        {
	            adaptiveDataWeight = config.dataWeight;
	            tape[graphCache.dataScaleNodeIdx].data.setMatrix({adaptiveDataWeight}, 1, 1);
	        }
	    }

	    std::cerr << "[weights] pdeScale=" << tape[graphCache.pdeScaleNodeIdx].data.getAt(0, 0)
          << " dataW=" << tape[graphCache.dataScaleNodeIdx].data.getAt(0, 0)
          << " dataL=" << currentBoundaryLoss;
		for (size_t k = 0; k < graphCache.equationLossNodeIndices.size(); ++k)
		{
		    std::cerr << " eq" << k << "W=" << equationWeights[k]
		              << " eq" << k << "L=" << tape[graphCache.equationLossNodeIndices[k]].data.getAt(0, 0);
		}
		std::cerr << "\n";
	}

	template <typename Derived>
	void accumulateGrad(int targetIdx, const Eigen::MatrixBase<Derived>& gradExpr)
	{
		if (targetIdx < graphCache.minTrainableNodeIdx || tape[targetIdx].op == CONSTANT) return;

		if (!graphCache.hasGrad[targetIdx])
		{
			graphCache.grads[targetIdx].mat = gradExpr;
			graphCache.hasGrad[targetIdx] = 1;
		}
		else
		{
			graphCache.grads[targetIdx].mat += gradExpr;
		}
	}

	template <typename Derived>
	void accumulateCollapsed(int targetIdx, const Eigen::MatrixBase<Derived>& gradExpr)
	{
		if (targetIdx < graphCache.minTrainableNodeIdx || tape[targetIdx].op == CONSTANT) return;

		const int tRows = graphCache.grads[targetIdx].getRows();
		const int tCols = graphCache.grads[targetIdx].getColumns();
		const int gRows = static_cast<int>(gradExpr.rows());
		const int gCols = static_cast<int>(gradExpr.cols());

		if (tRows == gRows && tCols == gCols)
		{
			accumulateGrad(targetIdx, gradExpr);
		}
		else if (tRows == 1 && tCols == 1)
		{
			const double s = gradExpr.sum();
			if (!graphCache.hasGrad[targetIdx])
			{
				graphCache.grads[targetIdx].mat(0, 0) = s;
				graphCache.hasGrad[targetIdx] = 1;
			}
			else
			{
				graphCache.grads[targetIdx].mat(0, 0) += s;
			}
		}
		else if (tCols == 1 && gCols > 1)
		{
			auto block = graphCache.scratch.topLeftCorner(gRows, gCols);
			block = gradExpr;
			accumulateGrad(targetIdx, block.rowwise().sum());
		}
		else if (tRows == 1 && gRows > 1)
		{
			auto block = graphCache.scratch.topLeftCorner(gRows, gCols);
			block = gradExpr;
			accumulateGrad(targetIdx, block.colwise().sum());
		}
	}

	void numericBackwardStep(int index)
	{
		if (!graphCache.hasGrad[index]) return;
		const Node& node = tape[index];

		if (node.op == CONSTANT || node.op == NONE) return;
		const RowMajorMatrix& g = graphCache.grads[index].mat;
		const int p0 = node.parentIndices[0].getIndex();
		const int p1 = node.parentIndices[1].getIndex();
		const RowMajorMatrix& A = tape[p0].data.mat;

		switch (node.op)
		{
			case ADD:
				accumulateCollapsed(p0, g);
				accumulateCollapsed(p1, g);
				break;
			case SUB:
				accumulateCollapsed(p0, g);
				accumulateCollapsed(p1, -g);
				break;
			case MUL:
			{
				const RowMajorMatrix& B = tape[p1].data.mat;
				if (B.rows() == 1 && B.cols() == 1)
					accumulateCollapsed(p0, g * B(0, 0));
				else if (B.cols() == 1 && g.cols() > 1)
					accumulateCollapsed(p0, (g.array().colwise() * B.col(0).array()).matrix());
				else
					accumulateCollapsed(p0, (B.array() * g.array()).matrix());

				if (A.rows() == 1 && A.cols() == 1)
					accumulateCollapsed(p1, g * A(0, 0));
				else if (A.cols() == 1 && g.cols() > 1)
					accumulateCollapsed(p1, (g.array().colwise() * A.col(0).array()).matrix());
				else
					accumulateCollapsed(p1, (A.array() * g.array()).matrix());
				
				break;
			}
			case DIV:
			{
				const RowMajorMatrix& B = tape[p1].data.mat;
				if (B.rows() == 1 && B.cols() == 1)
				{
					const double invB = 1.0 / B(0, 0);
					accumulateCollapsed(p0, g * invB);
					accumulateCollapsed(p1, (-A.array() * g.array()).matrix() * (invB * invB));
				}
				else if (B.cols() == 1 && g.cols() > 1)
				{
					accumulateCollapsed(p0, (g.array().colwise() / B.col(0).array()).matrix());
					accumulateCollapsed(p1, ((-A.array() * g.array()).colwise() / B.col(0).array().square()).matrix());
				}
				else if (A.rows() == 1 && A.cols() == 1)
				{
					accumulateCollapsed(p0, (g.array() / B.array()).matrix());
					accumulateCollapsed(p1, (-A(0, 0) * g.array() / B.array().square()).matrix());
				}
				else if (A.cols() == 1 && g.cols() > 1)
				{
					accumulateCollapsed(p0, (g.array() / B.array()).matrix());
					accumulateCollapsed(p1, ((g.array().colwise() * (-A.col(0).array())) / B.array().square()).matrix());
				}
				else
				{
					accumulateCollapsed(p0, (g.array() / B.array()).matrix());
					accumulateCollapsed(p1, (-A.array() * g.array() / B.array().square()).matrix());
				}
				break;
			}
			case MATMUL:
			{
				const RowMajorMatrix& B = tape[p1].data.mat;
				if (p0 >= graphCache.minTrainableNodeIdx && tape[p0].op != CONSTANT)
				{
					if (!graphCache.hasGrad[p0])
					{
						graphCache.grads[p0].mat.noalias() = g * B.transpose();
						graphCache.hasGrad[p0] = 1;
					}
					else
					{
						graphCache.grads[p0].mat.noalias() += g * B.transpose();
					}
				}
				if (p1 >= graphCache.minTrainableNodeIdx && tape[p1].op != CONSTANT)
				{
					if (!graphCache.hasGrad[p1])
					{
						graphCache.grads[p1].mat.noalias() = A.transpose() * g;
						graphCache.hasGrad[p1] = 1;
					}
					else
					{
						graphCache.grads[p1].mat.noalias() += A.transpose() * g;
					}
				}
				break;
			}
			case TRANSPOSE:
				accumulateGrad(p0, g.transpose());
				break;
			case SIN:
				accumulateGrad(p0, (A.array().cos() * g.array()).matrix());
				break;
			case COS:
				accumulateGrad(p0, (-A.array().sin() * g.array()).matrix());
				break;
			case TANH:
				accumulateGrad(p0, ((1.0 - node.data.mat.array().square()) * g.array()).matrix());
				break;
			case TAN:
			    accumulateGrad(p0, ((1.0 + node.data.mat.array().square()) * g.array()).matrix());
			    break;
			case SQRT:
			    accumulateGrad(p0, (g.array() / (2.0 * node.data.mat.array())).matrix());
			    break;
			case ABS:
			    accumulateGrad(p0, (A.array() >= 0.0).select(g, -g));
			    break;
			case LN:
				accumulateGrad(p0, (g.array() / A.array()).matrix());
				break;
			case EXP:
				accumulateGrad(p0, (node.data.mat.array() * g.array()).matrix());
				break;
			case POW:
			{
			    const double p = tape[p1].data.mat(0, 0);
			    if (p != 0.0)
			    {
			        if (p == 2.0)
			            accumulateGrad(p0, (2.0 * A.array() * g.array()).matrix());
			        else
			            accumulateGrad(p0, (A.array().abs() > 1e-15).select(p * A.array().pow(p - 1.0) * g.array(), 0.0).matrix());
			    }
			    if (p1 >= graphCache.minTrainableNodeIdx && tape[p1].op != CONSTANT)
			    {
			        accumulateCollapsed(p1, (A.array() > 1e-15).select(node.data.mat.array() * A.array().max(1e-15).log() * g.array(), 0.0).matrix());
			    }
			    break;
			}
			case SUM_COLS:
				accumulateGrad(p0, g.col(0).replicate(1, A.cols()));
				break;
			case SUM_ROWS:
				accumulateGrad(p0, g.row(0).replicate(A.rows(), 1));
				break;
			case EXTRACT_ROW:
				if (p0 >= graphCache.minTrainableNodeIdx && tape[p0].op != CONSTANT)
				{
					if (!graphCache.hasGrad[p0])
					{
						graphCache.grads[p0].mat.setZero();
						graphCache.hasGrad[p0] = 1;
					}
					graphCache.grads[p0].mat.row(p1) += g.row(0);
				}
				break;
			case INSERT_ROW:
				accumulateGrad(p0, g.row(p1));
				break;
			case CONCAT_ROWS:
			{
				const int r0 = tape[p0].data.getRows();
				const int r1 = tape[p1].data.getRows();
				accumulateGrad(p0, g.topRows(r0));
				accumulateGrad(p1, g.bottomRows(r1));
				break;
			}
			case EXTRACT_ROWS:
				if (p0 >= graphCache.minTrainableNodeIdx && tape[p0].op != CONSTANT)
				{
					const int numRows = node.data.getRows();
					if (!graphCache.hasGrad[p0])
					{
						graphCache.grads[p0].mat.setZero();
						graphCache.hasGrad[p0] = 1;
					}
					graphCache.grads[p0].mat.middleRows(p1, numRows) += g;
				}
				break;
			case INSERT_ROWS:
			{
				const int srcRows = tape[p0].data.getRows();
				accumulateGrad(p0, g.middleRows(p1, srcRows));
				break;
			}
			case CONSTANT:
			case NONE:
			case LESS_OP:
			case GREATER_OP:
			case LESSEQUAL_OP:
			case GREATEREQUAL_OP:
				break;
		}
	}
public:
	Network()
	{

	}
	Network(std::vector<Layer> newLayers)
	{
		layers = newLayers;
	}
	double getLambda() const { return lambda; }
	
	std::vector<Layer> getLayers()
	{
		return layers;
	}
	
	void setLayers(std::vector<Layer> newLayers)
	{
		layers = newLayers;
	}
	void setBoundaryConnection(const BoundaryConnection& bc)
	{
		boundaryConnection = bc;
		hasBoundaryConnection = true;
	}

	void setSubnetworks(std::vector<Subnetwork> subs) { subnetworks = std::move(subs);}

	void bindSubnetworksCompiled()
	{
	    subnetworkEvaluators.clear();
	    for (auto& sub : subnetworks)
	    {
	        sub.PrepareForBatch();
	        Subnetwork* ptr = &sub;
	        subnetworkEvaluators[sub.name] = [ptr](const std::vector<Value>& args) {
	            return ptr->forwardCompiled(args);
	        };
	    }
	}
	
	void bindSubnetworksFresh() const
	{
	    subnetworkEvaluators.clear();
	    for (const auto& sub : subnetworks)
	    {
	        const Subnetwork* ptr = &sub;
	        subnetworkEvaluators[sub.name] = [ptr](const std::vector<Value>& args) {
	            return ptr->forwardFresh(args);
	        };
	    }
	}

	Value forwardConstrained(const Value& inputVal, const Matrix& inputDiagonal, const Matrix& s)
	{
		auto forwardRaw = [&](const Value& xIn) -> Value
		{
			Value val = xIn;
			for (auto& layer : layers)
			{
				val = layer.forward(val);
			}
			return val;
		};
		Value diagVal = registerParam(inputDiagonal);
		Value sVal = registerParam(s);
		Value rawOut = forwardRaw(diagVal.matmul(inputVal) + sVal);
		if (!hasBoundaryConnection) return rawOut;

		int numIn = tape[inputVal.index.getIndex()].data.getRows();
		std::vector<Value> axisInputs(numIn);
		for (int d = 0; d < numIn; ++d)
		{
			axisInputs[d] = extractPartial(inputVal, d);
		}
		return boundaryConnection.applyWithNetwork(axisInputs, rawOut, forwardRaw);
	}
	void printNetwork()
	{
		for (int i = 0; i < layers.size(); i++)
		{
			std::cout << "Layer " << (i + 1) << ":" << std::endl;
			layers[i].print();
			std::cout << "\n";
		}
	}
	void PrepareForBatch()
	{
		for (int i = 0; i < layers.size(); i++)
		{
			layers[i].PrepareForBatch();
		}
	}
	int getDataWarmupEpochs(const ProblemConfig& config) const
	{
		if (dataBatches.empty()) return 0;
		return static_cast<int>(std::round(config.maxEpochs * config.dataWarmupFraction));
	}

	double computePdeScale(const ProblemConfig& config, int epoch) const
	{
		if (dataBatches.empty()) return 1.0;
		int warmupEpochs = getDataWarmupEpochs(config);
		if (epoch <= warmupEpochs) return 0.0;
		int rampEpochs = static_cast<int>(std::round(config.maxEpochs * config.pdeRampFraction));
		if (rampEpochs <= 0) return 1.0;
		double t = std::min(1.0, static_cast<double>(epoch - warmupEpochs) / static_cast<double>(rampEpochs));
		return 0.01 + 0.99 * t;
	}

	double getCosineLearningRate(const ProblemConfig& config, int epoch, int maxEpochs, double startLr, double endLr) const
	{
		int decayStart = (config.radStart > 0.0)
			? static_cast<int>(maxEpochs * config.radStart)
			: static_cast<int>(maxEpochs * 0.5);
		if (epoch <= decayStart || maxEpochs <= decayStart) return startLr;
		double progress = std::min(1.0, static_cast<double>(epoch - decayStart) / static_cast<double>(maxEpochs - decayStart));
		return endLr + .5 * (startLr - endLr) * (1.0 + std::cos(pi * progress));
	}

	double getCurrentLearningRate() const { return currentLearningRate; }
	double computeUnweightedEquationLossSum() const
	{
		double sum = 0.0;
		for (int eqLossIdx : graphCache.equationLossNodeIndices)
		{
			sum += tape[eqLossIdx].data.getAt(0, 0);
		}
		return sum;
	}

	void compileGraph(const Matrix& collocationInputs, const ProblemConfig& config, const Matrix& inputDiagonal, const Matrix& s, bool preserveAdaptiveWeight = false)
	{
		if (graphCache.isCompiled) return;
		InitializeTape();

		layerWeightNodeIndices.clear();
		layerBiasNodeIndices.clear();
		PrepareForBatch();
		for (size_t i = 0; i < layers.size(); i++)
		{
			layerWeightNodeIndices.push_back(layers[i].getWeightsNodeIndex());
			layerBiasNodeIndices.push_back(layers[i].getBiasesNodeIndex());
		}

		if (!preserveAdaptiveWeight && !hasLoadedAdaptiveWeight)
		{
			adaptiveDataWeight = config.dataWeight;
		}

		Value totalPhysicsLoss = computeDSLPDEPhysicsLoss(config, collocationInputs, inputDiagonal, s);
		Value totalDataLoss = computeDSLDataLoss(inputDiagonal, s);
		Value pdeScaleParam = registerParam(Matrix({1.0}, 1, 1));
		Value dataScaleParam = registerParam(Matrix({adaptiveDataWeight}, 1, 1));
		graphCache.pdeScaleNodeIdx = pdeScaleParam.index.getIndex();
		graphCache.dataScaleNodeIdx = dataScaleParam.index.getIndex();

		Value scaledPhysicsLoss = pdeScaleParam * totalPhysicsLoss;
		Value scaledDataLoss = dataScaleParam * totalDataLoss;
		Value totalLoss = dataBatches.empty() ? scaledPhysicsLoss : (scaledPhysicsLoss + scaledDataLoss);

		currentBoundaryLoss = computeUnweightedDataLossSum();
		currentPhysicsLoss = computeUnweightedEquationLossSum();
		graphCache.physicsLossNodeIdx = totalPhysicsLoss.index.getIndex();
		graphCache.boundaryLossNodeIdx = scaledDataLoss.index.getIndex();
		graphCache.dataLossRawNodeIdx = totalDataLoss.index.getIndex();
		graphCache.lossNodeIndex = totalLoss.index.getIndex();
		graphCache.compiledTapeSize = static_cast<int>(tape.size());
		graphCache.isCompiled = true;

		graphCache.grads.resize(graphCache.compiledTapeSize);
		graphCache.hasGrad.assign(graphCache.compiledTapeSize, 0);
		for (int i = 0; i < graphCache.compiledTapeSize; ++i)
		{
			graphCache.grads[i] = Matrix(tape[i].data.getRows(), tape[i].data.getColumns());
		}
		int minIdx = graphCache.compiledTapeSize;
		for (int idx : layerWeightNodeIndices) minIdx = std::min(minIdx, idx);
		for (int idx : layerBiasNodeIndices) minIdx = std::min(minIdx, idx);
		for (const auto& sub : subnetworks)
		{
			for (int idx : sub.weightNodeIndices) minIdx = std::min(minIdx, idx);
			for (int idx : sub.biasNodeIndices) minIdx = std::min(minIdx, idx);
		}
		for (const auto& [name, idx] : trainableParamNodeIndices) minIdx = std::min(minIdx, idx);
		graphCache.minTrainableNodeIdx = std::max(2, minIdx);
		graphCache.isLive.assign(graphCache.compiledTapeSize, 0);
		std::vector<int> stack = {graphCache.lossNodeIndex};
		graphCache.isLive[graphCache.lossNodeIndex] = 1;
		while (!stack.empty())
		{
			int curr = stack.back();
			stack.pop_back();
			OpType op = tape[curr].op;
			if (op == CONSTANT || op == NONE) continue;

			int p0 = tape[curr].parentIndices[0].getIndex();
			if (p0 >= 2 && !graphCache.isLive[p0])
			{
				graphCache.isLive[p0] = 1;
				stack.push_back(p0);
			}
			if (op != EXTRACT_ROW && op != INSERT_ROW && op != EXTRACT_ROWS && op != INSERT_ROWS)
			{
				int p1 = tape[curr].parentIndices[1].getIndex();
				if (p1 >= 2 && !graphCache.isLive[p1])
				{
					graphCache.isLive[p1] = 1;
					stack.push_back(p1);
				}
			}
		}

		int maxR = 1, maxC = 1;
		for (int i = 0; i < graphCache.compiledTapeSize; ++i)
		{
			maxR = std::max(maxR, tape[i].data.getRows());
			maxC = std::max(maxC, tape[i].data.getColumns());
		}
		graphCache.scratch.resize(maxR, maxC);
	}

	void train(const Matrix& collocationInputs, const ProblemConfig& config, int epoch, const Matrix& inputDiagonal, const Matrix& s)
	{
		if (!graphCache.isCompiled)
		{
			compileGraph(collocationInputs, config, inputDiagonal, s);
		}

		tape[collocationInputNodeIdx].data = collocationInputs;
		for (size_t i = 0; i < layers.size(); i++)
		{
			tape[layerWeightNodeIndices[i]].data = layers[i].getWeights();
			tape[layerBiasNodeIndices[i]].data = layers[i].getBiases();
		}
		for (auto& sub : subnetworks)
		{
			for (size_t i = 0; i < sub.layers.size(); i++)
			{	
				tape[sub.weightNodeIndices[i]].data = sub.layers[i].getWeights();
				tape[sub.biasNodeIndices[i]].data = sub.layers[i].getBiases();
			}
			
		}
		for (auto& [paramName, nodeIdx] : trainableParamNodeIndices)
		{
			tape[nodeIdx].data.setMatrix({trainableParamValues[paramName]}, 1, 1);
		}
		
		const int warmupEpochs = getDataWarmupEpochs(config);
		const bool inDataWarmup = (epoch <= warmupEpochs);
		const double pdeScale = computePdeScale(config, epoch);
		tape[graphCache.pdeScaleNodeIdx].data.setMatrix({pdeScale}, 1, 1);
		tape[graphCache.dataScaleNodeIdx].data.setMatrix({adaptiveDataWeight}, 1, 1);

		for (int i = 2; i < graphCache.compiledTapeSize; i++)
		{
			if (graphCache.isLive[i]) EvaluateNodeForward(i);
		}
		currentBoundaryLoss = computeUnweightedDataLossSum();
		currentPhysicsLoss = computeUnweightedEquationLossSum();

		if (inDataWarmup)
		{
			// Backprop strictly through the data anchor so wrong/exploding
			// initial PDE residuals never contaminate the warm-up fit.
			runBackwardPass(graphCache.boundaryLossNodeIdx);
		}
		else
		{
			const bool needsRebalance = config.rebalanceEquations ||
			                            config.adaptiveDataWeight ||
			                            (dataBatches.size() > 1);
			const bool hasMultiLoss = (graphCache.equationLossNodeIndices.size() > 1) ||
			                          (graphCache.dataLossNodeIndices.size() > 1 || !dataBatches.empty());
			if (needsRebalance && hasMultiLoss && (epoch == warmupEpochs + 1 || epoch % std::max(1, config.rebalanceInterval) == 0))
			{
				updateEquationLossWeights(config);
			}
			runBackwardPass(graphCache.lossNodeIndex);

			const int constStartEpoch = std::max(
				warmupEpochs,
				static_cast<int>(std::round(config.maxEpochs * config.trainableConstantStart)));
			if (epoch > constStartEpoch)
			{
				updateTrainableConstants(config, epoch - constStartEpoch,
				                         std::max(1, config.maxEpochs - constStartEpoch),
				                         config.trainableConstantLr);
			}
		}

		bool isSiren = !layers.empty() && layers[0].getActivationMode() == 1;
		double lrScale = isSiren ? 0.2 : 1.0;
		currentLearningRate = getCosineLearningRate(config, epoch, config.maxEpochs,
		                                            config.learningRate * lrScale,
		                                            config.minLr * lrScale);

		for (size_t i = 0; i < layers.size(); i++)
		{
			int wIdx = layerWeightNodeIndices[i];
			int bIdx = layerBiasNodeIndices[i];
			if (!graphCache.hasGrad[wIdx]) graphCache.grads[wIdx].mat.setZero();
			if (!graphCache.hasGrad[bIdx]) graphCache.grads[bIdx].mat.setZero();

			layers[i].Adam(epoch, currentLearningRate, graphCache.grads[wIdx], graphCache.grads[bIdx]);
		}
		if (!inDataWarmup)
		{
			const int subEpoch = epoch - warmupEpochs;
			for (auto& sub : subnetworks)
			{
				for (size_t i = 0; i < sub.layers.size(); i++)
				{
					int wIdx = sub.weightNodeIndices[i];
					int bIdx = sub.biasNodeIndices[i];
					if (!graphCache.hasGrad[wIdx]) graphCache.grads[wIdx].mat.setZero();
					if (!graphCache.hasGrad[bIdx]) graphCache.grads[bIdx].mat.setZero();

					sub.layers[i].Adam(subEpoch, currentLearningRate, graphCache.grads[wIdx], graphCache.grads[bIdx]);
				}
			}
		}
		tape.resize(graphCache.compiledTapeSize);
	}
	void storeWeightMatricies()
	{
		std::string networkString = "";
		networkString += "Layers: " + std::to_string(layers.size());
		for (int i = 0; i < layers.size(); i++)
		{
			std::string weightString = "";
			std::string biasString = "";
			std::string weightsPerNeuron = std::to_string(layers[i].getWeights().getColumns());
			std::string neurons = std::to_string(layers[i].getBiases().getRows());
			std::vector<double> weightMatList = layers[i].getWeights().getMatrixData();
			std::vector<double> biasList = layers[i].getBiases().getMatrixData();
			for(int k = 0; k < weightMatList.size(); k++)
			{
				weightString += std::to_string(weightMatList[k]) + ",";
			}
			for (int k = 0; k < biasList.size(); k++)
			{
				biasString += std::to_string(biasList[k]) + ",";
			}
			networkString += "Layer " + std::to_string(i + 1) + ":\n" + neurons + "x" + weightsPerNeuron + "\n" + weightString + "\n" + biasString + "\n";
		}
		std::cout << networkString << std::endl;
	}
	void saveNetworkToDiskBinary(std::string networkName, std::string networkVersion, int epochs)
	{
		for (int i = 0; i < layers.size(); i++)
		{
			layers[i].saveMatriciesAsBinary(networkName, networkVersion, i + 1);
		}
		saveEpochNumberAsBinary(networkName, networkVersion, epochs);
	}
	void loadNetworkFromDiskBinary(std::string networkName, std::string networkVersion)
	{
		for (int i = 0; i < layers.size(); i++)
		{
			layers[i].loadMatriciesFromBinary(networkName, networkVersion, i + 1);
		}
	}
	Value getOutputDerivative(const Vector& input, int derivativeOrder, int pointStart, const Matrix& inputDiagonal, const Matrix& s)
	{
	    //Forward pass
	    Matrix currentInput = Vector2Matrix(input);
		Value diagVal = registerParam(inputDiagonal);
		Value sVal = registerParam(s);
		
		Value inputVal = registerParam(currentInput);
		Value val = diagVal.matmul(inputVal) + sVal;
		
		Value x = inputVal;
	    for (size_t i = 0; i < layers.size(); i++)
	    {
	        val = layers[i].forward(val);
	    }

		for (size_t d = 0; d < derivativeOrder; d++)
		{
			backwardfull(val.index.getIndex(), pointStart - 1);
			val = tape[x.index.getIndex()].gradient;
		}
		return val;
	}

	double getCurrentBoundaryLoss() { return currentBoundaryLoss; }
	double getCurrentPhysicsLoss() { return currentPhysicsLoss; }
	
	double evaluateValidationLoss(const Matrix& valInputs)
	{
		if (!graphCache.isCompiled) return currentPhysicsLoss;
		tape[collocationInputNodeIdx].data = valInputs;
		for (int i = 2; i < graphCache.compiledTapeSize; i++)
		{
			if (graphCache.isLive[i]) EvaluateNodeForward(i);
		}
		return computeUnweightedEquationLossSum();
	}

	Value computeDSLPDEPhysicsLoss(const ProblemConfig& config, const Matrix& collocationInputs, const Matrix& inputDiagonal, const Matrix& s)
	{
		Value inputVal = registerParam(collocationInputs);
		collocationInputNodeIdx = inputVal.index.getIndex();
		
		environment["__input_tensor"] = inputVal;

		for (size_t i = 0; i < config.inputNames.size(); ++i)
		{
			environment["__axis_" + config.inputNames[i]] = static_cast<int>(i);
			environment[config.inputNames[i]] = extractPartial(inputVal, i);
		}

		trainableParamNodeIndices.clear();
		for (const auto& [paramName, initialVal] : config.trainableConstants)
		{
			if (trainableParamValues.find(paramName) == trainableParamValues.end())
			{
				trainableParamValues[paramName] = initialVal;
			}

			Matrix paramMat({trainableParamValues[paramName]}, 1, 1);
			Value paramVal = registerParam(paramMat);

			trainableParamNodeIndices[paramName] = paramVal.index.getIndex();
			environment[paramName] = paramVal;
		}

		Value currentVal = forwardConstrained(inputVal, inputDiagonal, s);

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

		equationWeights.assign(config.equationAsts.size(), 1.0);
		graphCache.equationLossNodeIndices.clear();
		graphCache.equationWeightNodeIndices.clear();
		

		bindSubnetworksCompiled();
		Value totalPhysicsLoss = CreateConstant(0.0);
		for (size_t eqIdx = 0; eqIdx < config.equationAsts.size(); ++eqIdx)
		{
			LanguageValue resVal = config.equationAsts[eqIdx]->evaluate();
			Value residual = std::get<Value>(resVal);

			Value meanLoss = residual.pow(2.0).sum_cols().sum_rows() / static_cast<double>(collocationInputs.getColumns());
			Value weightParam = registerParam(Matrix({equationWeights[eqIdx]}, 1, 1));

			graphCache.equationLossNodeIndices.push_back(meanLoss.index.getIndex());
			graphCache.equationWeightNodeIndices.push_back(weightParam.index.getIndex());

			totalPhysicsLoss = totalPhysicsLoss + (weightParam * meanLoss);
		}

		return totalPhysicsLoss;
	}

	void updateTrainableConstants(const ProblemConfig& config, int epoch, int maxEpochs, double initialLr = .05)
	{
		if (trainableParamNodeIndices.empty()) return;
		double floorLr = std::min(initialLr, config.minLr);
		double learningRate = getCosineLearningRate(config, epoch, maxEpochs, initialLr, floorLr);
		std::unordered_map<std::string, double> clippedGrads;
		double rmsSum = 0.0;
		int activeCount = 0;
		
		for (auto& [paramName, nodeIdx] : trainableParamNodeIndices)
		{
			if (!graphCache.hasGrad[nodeIdx]) continue;
			double rawGrad = graphCache.grads[nodeIdx].mat.sum();
			if (!std::isfinite(rawGrad)) continue;
			
			double maxNorm = 50.0;
			if (std::abs(rawGrad) > maxNorm)
			{
				rawGrad = (rawGrad / std::abs(rawGrad)) * maxNorm;
			}
			clippedGrads[paramName] = rawGrad;

			double &rms = trainableParamGradRms[paramName];
			double absG = std::abs(rawGrad);
			rms = (epoch == 1) ? absG : (.9 * rms + .1 * absG);
			rmsSum += rms;
			activeCount++;
		}

		double meanRms = (activeCount > 0) ? (rmsSum / static_cast<double>(activeCount)) : 0.0;

		for (const auto& [paramName, rawGrad] : clippedGrads)
		{
			double &m = trainableParamMomentum[paramName];
			double &v = trainableParamVariance[paramName];

			m = beta1 * m + (1.0 - beta1) * rawGrad;
			v = beta2 * v + (1.0 - beta2) * (rawGrad * rawGrad);

			double mHat = m / (1.0 - std::pow(beta1, epoch));
			double vHat = v / (1.0 - std::pow(beta2, epoch));

			trainableParamValues[paramName] -= learningRate * mHat / (std::sqrt(vHat) + epsilon);

			if (epoch % 50 == 0 || epoch == 1)
			{
				std::cout << "{\"type\":\"param\",\"name\":\"" << EscapeJSON(paramName)
              	<< "\",\"value\":" << trainableParamValues[paramName]
              	<< ",\"grad\":" << rawGrad << "}\n" << std::flush;
			}
		}
		
	}
	const std::unordered_map<std::string, double>& getTrainableParamValues() const
	{
		return trainableParamValues;
	}
	Matrix chooseRARPoints(const Matrix& testMat, const ProblemConfig& config, const Matrix& inputDiagonal, const Matrix& s, std::mt19937* externalRng = nullptr)
	{

		int originalTapeSize = tape.size();
		auto savedEvaluators = subnetworkEvaluators;
		bindSubnetworksFresh();

    	Value inputVal = registerParam(testMat);
    	environment["__input_tensor"] = inputVal;

    	for (const auto& [paramName, value] : getTrainableParamValues())
    	{
    	    environment[paramName] = CreateConstant(value);
    	}

    	for (size_t i = 0; i < config.inputNames.size(); ++i)
    	{
    	    environment["__axis_" + config.inputNames[i]] = static_cast<int>(i);
    	    environment[config.inputNames[i]] = extractPartial(inputVal, static_cast<int>(i));
    	}

		Value currentVal = forwardConstrained(inputVal, inputDiagonal, s);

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
    	
		Value combinedResidual = CreateConstant(0.0);
		for (size_t eqIdx = 0; eqIdx < config.equationAsts.size(); ++eqIdx)
		{
			Value residual = std::get<Value>(config.equationAsts[eqIdx]->evaluate());
			Value pointSqError = residual.pow(2.0).sum_rows();
			double w = (eqIdx < equationWeights.size()) ? equationWeights[eqIdx] : 1.0;
			combinedResidual = combinedResidual + (pointSqError * w);
		}
		combinedResidual = combinedResidual.pow(0.5);

        const Matrix& resMat = tape[combinedResidual.index.getIndex()].data;

		int totalPoints = testMat.getColumns();
		std::vector<double> weights(totalPoints, 0.0);
		double meanResidual = 0.0;

		for (int p = 0; p < totalPoints; p++)
		{
			double r = std::abs(resMat.getAt(0, p));
			weights[p] = r;
			meanResidual += r;
		}
		meanResidual = std::max(meanResidual / static_cast<double>(totalPoints), 1e-12);

		const double k = 1.5;
		const double c = 1.0;

		for (int p = 0; p < totalPoints; p++)
		{
			weights[p] = std::pow(weights[p] / meanResidual, k) + c;
		}

		static thread_local std::mt19937 fallbackGen(std::random_device{}());
		std::mt19937& gen = externalRng ? *externalRng : fallbackGen;
		std::discrete_distribution<int> dist(weights.begin(), weights.end());

		int numRows = testMat.getRows();
		int pointsPerBatch = config.pointsPerBatch;
		std::vector<double> outMatData(numRows * pointsPerBatch, 0.0);
		const std::vector<double>& testData = testMat.getMatrixData();

		for (int i = 0; i < pointsPerBatch; i++)
		{
			int pointIdx = dist(gen);
			for (int d = 0; d < numRows; d++)
			{
				int srcIdx = d * totalPoints + pointIdx;
				int dstIdx = d * pointsPerBatch + i;
				outMatData[dstIdx] = testData[srcIdx];
			}
		}
		tape.resize(originalTapeSize);
		subnetworkEvaluators = std::move(savedEvaluators);

		return Matrix(outMatData, numRows, pointsPerBatch);
	}

	void runLBFGS(const Matrix& collocationInputs, const ProblemConfig& config, const Matrix* valInputs = nullptr)
	{
		if (!graphCache.isCompiled || config.lbfgsSteps <= 0) return;

		// Deterministic ordering for unordered_map trainable constants
		std::vector<std::string> allParamNames;
		allParamNames.reserve(trainableParamNodeIndices.size());
		for (const auto& [name, _] : trainableParamNodeIndices)
		{
			allParamNames.push_back(name);
		}
		std::sort(allParamNames.begin(), allParamNames.end());

		std::vector<std::string> paramNames;
		if (!config.lbfgsFreezeConstants)
		{
			paramNames = allParamNames;
		}

		auto countParams = [&]() -> size_t
		{
			size_t n = paramNames.size();
			for (const auto& l : layers)
				n += static_cast<size_t>(l.getWeights().getSize() + l.getBiases().getSize());
			for (const auto& sub : subnetworks)
				for (const auto& l : sub.layers)
					n += static_cast<size_t>(l.getWeights().getSize() + l.getBiases().getSize());
			return n;
		};

		const size_t totalParams = countParams();
		if (totalParams == 0) return;

		auto packMatrix = [](const Matrix& m, std::vector<double>& out, size_t& offset)
		{
			const int rows = m.getRows();
			const int cols = m.getColumns();
			for (int r = 0; r < rows; ++r)
				for (int c = 0; c < cols; ++c)
					out[offset++] = m.mat(r, c);
		};

		auto unpackMatrix = [](const std::vector<double>& in, size_t& offset, int rows, int cols) -> Matrix
		{
			std::vector<double> buf(static_cast<size_t>(rows) * static_cast<size_t>(cols));
			for (size_t k = 0; k < buf.size(); ++k) buf[k] = in[offset++];
			return Matrix(buf, rows, cols);
		};

		auto packTheta = [&](std::vector<double>& theta)
		{
			size_t off = 0;
			for (const auto& l : layers)
			{
				packMatrix(l.getWeights(), theta, off);
				packMatrix(l.getBiases(), theta, off);
			}
			for (const auto& sub : subnetworks)
			{
				for (const auto& l : sub.layers)
				{
					packMatrix(l.getWeights(), theta, off);
					packMatrix(l.getBiases(), theta, off);
				}
			}
			for (const auto& name : paramNames)
			{
				theta[off++] = trainableParamValues[name];
			}
		};

		auto unpackTheta = [&](const std::vector<double>& theta)
		{
			size_t off = 0;
			for (size_t i = 0; i < layers.size(); ++i)
			{
				const Matrix& wRef = layers[i].getWeights();
				const Matrix& bRef = layers[i].getBiases();
				Matrix wMat = unpackMatrix(theta, off, wRef.getRows(), wRef.getColumns());
				Matrix bMat = unpackMatrix(theta, off, bRef.getRows(), bRef.getColumns());
				layers[i].setWeightsMatrix(wMat);
				layers[i].setBiasesVector(bMat);
				tape[layerWeightNodeIndices[i]].data = wMat;
				tape[layerBiasNodeIndices[i]].data = bMat;
			}
			for (auto& sub : subnetworks)
			{
				for (size_t i = 0; i < sub.layers.size(); ++i)
				{
					const Matrix& wRef = sub.layers[i].getWeights();
					const Matrix& bRef = sub.layers[i].getBiases();
					Matrix wMat = unpackMatrix(theta, off, wRef.getRows(), wRef.getColumns());
					Matrix bMat = unpackMatrix(theta, off, bRef.getRows(), bRef.getColumns());
					sub.layers[i].setWeightsMatrix(wMat);
					sub.layers[i].setBiasesVector(bMat);
					tape[sub.weightNodeIndices[i]].data = wMat;
					tape[sub.biasNodeIndices[i]].data = bMat;
				}
			}
			for (const auto& name : paramNames)
			{
				double v = theta[off++];
				trainableParamValues[name] = v;
				tape[trainableParamNodeIndices[name]].data.setMatrix({v}, 1, 1);
			}
		};

		auto packNodeGrad = [&](int nodeIdx, std::vector<double>& g, size_t& off)
		{
			const int rows = graphCache.grads[nodeIdx].getRows();
			const int cols = graphCache.grads[nodeIdx].getColumns();
			if (graphCache.hasGrad[nodeIdx])
			{
				const RowMajorMatrix& gm = graphCache.grads[nodeIdx].mat;
				for (int r = 0; r < rows; ++r)
					for (int c = 0; c < cols; ++c)
						g[off++] = gm(r, c);
			}
			else
			{
				for (int k = 0; k < rows * cols; ++k) g[off++] = 0.0;
			}
		};

		auto evalForward = [&](const std::vector<double>& candidate, double& outLoss) -> bool
		{
			unpackTheta(candidate);
			for (int i = 2; i < graphCache.compiledTapeSize; ++i)
			{
				if (graphCache.isLive[i]) EvaluateNodeForward(i);
			}
			outLoss = tape[graphCache.lossNodeIndex].data.getAt(0, 0);
			return std::isfinite(outLoss);
		};

		auto evalGrad = [&](std::vector<double>& outGrad) -> bool
		{
			runBackwardPass(graphCache.lossNodeIndex);
			size_t off = 0;
			for (size_t i = 0; i < layers.size(); ++i)
			{
				packNodeGrad(layerWeightNodeIndices[i], outGrad, off);
				packNodeGrad(layerBiasNodeIndices[i], outGrad, off);
			}
			for (const auto& sub : subnetworks)
			{
				for (size_t i = 0; i < sub.layers.size(); ++i)
				{
					packNodeGrad(sub.weightNodeIndices[i], outGrad, off);
					packNodeGrad(sub.biasNodeIndices[i], outGrad, off);
				}
			}
			for (const auto& name : paramNames)
			{
				const int idx = trainableParamNodeIndices[name];
				outGrad[off++] = graphCache.hasGrad[idx] ? graphCache.grads[idx].mat.sum() : 0.0;
			}
			for (double v : outGrad)
			{
				if (!std::isfinite(v)) return false;
			}
			return true;
		};

		auto dot = [](const std::vector<double>& a, const std::vector<double>& b) -> double
		{
			double s = 0.0;
			for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
			return s;
		};

		auto vecNorm = [&](const std::vector<double>& a) -> double
		{
			return std::sqrt(dot(a, a));
		};

		// Lock collocation points, PDE scale = 1.0, and loss weights for a stationary objective
		tape[collocationInputNodeIdx].data = collocationInputs;
		tape[graphCache.pdeScaleNodeIdx].data.setMatrix({1.0}, 1, 1);
		if (!config.adaptiveDataWeight)
		{
			adaptiveDataWeight = config.dataWeight;
		}
		tape[graphCache.dataScaleNodeIdx].data.setMatrix({adaptiveDataWeight}, 1, 1);

		std::vector<double> theta(totalParams, 0.0), grad(totalParams, 0.0);
		packTheta(theta);

		double loss = 0.0;
		if (!evalForward(theta, loss) || !evalGrad(grad))
		{
			std::cerr << "[lbfgs] abort: non-finite initial loss/grad\n";
			return;
		}
		std::cerr << "[lbfgs] start loss=" << loss
		          << " dataW=" << adaptiveDataWeight
		          << " dataL=" << computeUnweightedDataLossSum()
		          << " freeze=" << (config.lbfgsFreezeConstants ? 1 : 0)
		          << " fresh_uniform=" << (config.lbfgsFreshUniform ? 1 : 0);
		for (const auto& name : allParamNames)
			std::cerr << " " << name << "=" << trainableParamValues[name];
		std::cerr << "\n";

		std::vector<double> bestTheta = theta;
		double bestLoss = loss;

		std::vector<std::vector<double>> sHist, yHist;
		std::vector<double> rhoHist;
		const size_t maxHist = static_cast<size_t>(std::max(1, config.lbfgsHistory));

		std::vector<double> q(totalParams), r(totalParams), dir(totalParams);
		std::vector<double> thetaNew(totalParams), gradNew(totalParams);
		std::vector<double> sVec(totalParams), yVec(totalParams);

		int stallCount = 0;
		auto lbfgsStart = std::chrono::steady_clock::now();

		std::string stopReason = "max_steps";

		for (int step = 1; step <= config.lbfgsSteps; ++step)
		{
			double gNorm = vecNorm(grad);
			if (!std::isfinite(gNorm) || gNorm <= config.lbfgsTol)
			{
				stopReason = "grad_tol";
				break;
			}
			auto computeDirection = [&]()
			{
				if (sHist.empty())
				{
					double scale = 1.0 / std::max(1.0, gNorm);
					for (size_t i = 0; i < totalParams; ++i) dir[i] = -grad[i] * scale;
					return;
				}
				const size_t m = sHist.size();
				std::vector<double> alpha(m, 0.0);
				q = grad;
				for (int i = static_cast<int>(m) - 1; i >= 0; --i)
				{
					alpha[i] = rhoHist[i] * dot(sHist[i], q);
					for (size_t j = 0; j < totalParams; ++j) q[j] -= alpha[i] * yHist[i][j];
				}
				double yyLast = dot(yHist.back(), yHist.back());
				double syLast = dot(sHist.back(), yHist.back());
				double gamma = (yyLast > 1e-24) ? (syLast / yyLast) : 1.0;
				for (size_t j = 0; j < totalParams; ++j) r[j] = gamma * q[j];

				for (size_t i = 0; i < m; ++i)
				{
					double beta = rhoHist[i] * dot(yHist[i], r);
					double diff = alpha[i] - beta;
					for (size_t j = 0; j < totalParams; ++j) r[j] += sHist[i][j] * diff;
				}
				for (size_t j = 0; j < totalParams; ++j) dir[j] = -r[j];
			};

			computeDirection();
			double dirDeriv = dot(grad, dir);
			bool usedFallback = false;
			if (!std::isfinite(dirDeriv) || dirDeriv >= 0.0)
			{
				sHist.clear();
				yHist.clear();
				rhoHist.clear();
				computeDirection();
				dirDeriv = dot(grad, dir);
				usedFallback = true;
			}

			// Armijo backtracking line search
			auto lineSearch = [&](double& acceptedAlpha, double& acceptedLoss) -> bool
			{
				const double c1 = 1e-4;
				double alpha = 1.0;
				for (int ls = 0; ls < 20; ++ls)
				{
					for (size_t i = 0; i < totalParams; ++i)
						thetaNew[i] = theta[i] + alpha * dir[i];

					double candLoss = 0.0;
					if (evalForward(thetaNew, candLoss) && candLoss <= loss + c1 * alpha * dirDeriv)
					{
						acceptedAlpha = alpha;
						acceptedLoss = candLoss;
						return true;
					}
					alpha *= 0.5;
				}
				return false;
			};

			double acceptedAlpha = 1.0;
			double newLoss = loss;
			bool accepted = lineSearch(acceptedAlpha, newLoss);

			if (!accepted && !usedFallback && !sHist.empty())
			{
				sHist.clear();
				yHist.clear();
				rhoHist.clear();
				computeDirection();
				dirDeriv = dot(grad, dir);
				accepted = lineSearch(acceptedAlpha, newLoss);
			}

			if (!accepted)
			{
				stopReason = "line_search_failed";
				break;
			}

			if (!evalGrad(gradNew))
			{
				stopReason = "non_finite_grad";
				break;
			}

			for (size_t i = 0; i < totalParams; ++i)
			{
				sVec[i] = thetaNew[i] - theta[i];
				yVec[i] = gradNew[i] - grad[i];
			}
			double sy = dot(sVec, yVec);
			double ss = dot(sVec, sVec);
			double yy = dot(yVec, yVec);
			if (std::isfinite(sy) && std::isfinite(yy) && sy > 1e-10 * std::sqrt(ss * yy) && yy > 1e-24)
			{
				if (sHist.size() == maxHist)
				{
					sHist.erase(sHist.begin());
					yHist.erase(yHist.begin());
					rhoHist.erase(rhoHist.begin());
				}
				sHist.push_back(sVec);
				yHist.push_back(yVec);
				rhoHist.push_back(1.0 / sy);
			}

			double prevLoss = loss;
			theta = thetaNew;
			grad = gradNew;
			loss = newLoss;

			if (loss < bestLoss)
			{
				bestLoss = loss;
				bestTheta = theta;
			}

			currentBoundaryLoss = computeUnweightedDataLossSum();
			currentPhysicsLoss = computeUnweightedEquationLossSum();

			if (step == 1 || step % 10 == 0 || step == config.lbfgsSteps)
			{
				double newGNorm = vecNorm(gradNew);
				std::cerr << "[lbfgs] step=" << step
				          << " loss=" << loss
				          << " dataW=" << adaptiveDataWeight
				          << " dataL=" << currentBoundaryLoss;
				for (size_t k = 0; k < graphCache.equationLossNodeIndices.size(); ++k)
				{
					std::cerr << " eq" << k << "L=" << tape[graphCache.equationLossNodeIndices[k]].data.getAt(0, 0);
				}
				std::cerr << " gNorm=" << newGNorm << " alpha=" << acceptedAlpha;
				for (const auto& name : allParamNames)
					std::cerr << " " << name << "=" << trainableParamValues[name];
				std::cerr << "\n";

				double valPhysicsLoss = currentPhysicsLoss;
				if (valInputs != nullptr && valInputs->getColumns() > 0)
				{
					valPhysicsLoss = evaluateValidationLoss(*valInputs);
					tape[collocationInputNodeIdx].data = collocationInputs;
				}

				double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - lbfgsStart).count();
				double stepsPerSec = static_cast<double>(step) / std::max(1e-6, elapsed);
				double etaSec = static_cast<double>(config.lbfgsSteps - step) / std::max(1e-6, stepsPerSec);
				std::cout
					<< "{\"type\":\"progress\","
					<< "\"epoch\":" << (config.maxEpochs + step) << ","
					<< "\"max_epochs\":" << (config.maxEpochs + config.lbfgsSteps) << ","
					<< "\"rar_active\":true,"
					<< "\"epochs_per_sec\":" << stepsPerSec << ","
					<< "\"eta_seconds\":" << etaSec << ","
					<< "\"learning_rate\":" << acceptedAlpha << ","
					<< "\"boundary_loss\":" << currentBoundaryLoss << ","
					<< "\"physics_loss\":" << currentPhysicsLoss << ","
					<< "\"val_physics_loss\":" << valPhysicsLoss
					<< "}\n" << std::flush;
			}
			if (step % 20 == 0 || step == config.lbfgsSteps)
			{
				for (const auto& name : paramNames)
				{
					const int idx = trainableParamNodeIndices[name];
					double gVal = graphCache.hasGrad[idx] ? graphCache.grads[idx].mat.sum() : 0.0;
					std::cout << "{\"type\":\"param\",\"name\":\"" << EscapeJSON(name)
					          << "\",\"value\":" << trainableParamValues[name]
					          << ",\"grad\":" << gVal << "}\n" << std::flush;
				}
			}

			if (std::abs(prevLoss - loss) <= 1e-12 * std::max(1.0, std::abs(prevLoss)))
			{
				if (++stallCount >= 3)
				{
					stopReason = "stalled";
					break;
				}
			}
			else
			{
				stallCount = 0;
			}
		}

		// Restore best iterate so L-BFGS can never regress below the Adam solution
		double finalLoss = 0.0;
		evalForward(bestTheta, finalLoss);
		currentBoundaryLoss = computeUnweightedDataLossSum();
		currentPhysicsLoss = computeUnweightedEquationLossSum();

		std::cerr << "[lbfgs] done reason=" << stopReason
		          << " bestLoss=" << bestLoss;
		for (const auto& name : allParamNames)
			std::cerr << " " << name << "=" << trainableParamValues[name];
		std::cerr << "\n";

		for (const auto& name : allParamNames)
		{
			std::cout << "{\"type\":\"param\",\"name\":\"" << EscapeJSON(name)
			          << "\",\"value\":" << trainableParamValues[name]
			          << ",\"grad\":0}\n" << std::flush;
		}
	}
	
	static void appendLayersJSON(std::ostringstream& json, const std::vector<Layer>& layerList)
	{
		json << "[";
		for (size_t i = 0; i < layerList.size(); ++i)
		{
			if (i > 0) json << ",";
			const Matrix& w = layerList[i].getWeights();
			const Matrix& b = layerList[i].getBiases();
			const auto& wData = w.getMatrixData();
			const auto& bData = b.getMatrixData();

			json << "{"
				 << "\"rows\":" << w.getRows() << ","
				 << "\"cols\":" << w.getColumns() << ","
				 << "\"activation_mode\":" << layerList[i].getActivationMode() << ","
				 << "\"omega0\":" << layerList[i].getOmega0() << ","
				 << "\"weights\":[";
			for (size_t k = 0; k < wData.size(); ++k)
			{
				if (k > 0) json << ",";
				json << wData[k];
			}
			json << "],\"biases\":[";
			for (size_t k = 0; k < bData.size(); ++k)
			{
				if (k > 0) json << ",";
				json << bData[k];
			}
			json << "]}";
		}
		json << "]";
	}

	void printSubnetworkGraphsJSON() const
	{
	    for (const auto& sub : subnetworks)
	    {
	        int dim = static_cast<int>(sub.inputBounds.size());
	        if (dim < 1 || dim > 3) continue;

	        int steps = (dim == 1) ? 200 : ((dim == 2) ? 35 : 15);
	        int totalPts = 1;
	        for (int d = 0; d < dim; ++d) totalPts *= steps;

	        std::vector<double> grid(dim * totalPts, 0.0);
	        std::vector<int> idx(dim, 0);
	        for (int p = 0; p < totalPts; ++p)
	        {
	            for (int d = 0; d < dim; ++d)
	            {
	                double lo = sub.inputBounds[d].first;
	                double hi = sub.inputBounds[d].second;
	                double t = (steps > 1) ? static_cast<double>(idx[d]) / (steps - 1) : 0.0;
	                grid[d * totalPts + p] = lo + t * (hi - lo);
	            }
	            for (int d = dim - 1; d >= 0; --d) { if (++idx[d] < steps) break; idx[d] = 0; }
	        }

	        InitializeTape();
	        std::vector<Value> argVals;
	        for (int d = 0; d < dim; ++d)
	        {
	            std::vector<double> row(grid.begin() + d * totalPts, grid.begin() + (d + 1) * totalPts);
	            argVals.push_back(registerParam(Matrix(row, 1, totalPts)));
	        }
	        Value outVal = sub.forwardFresh(argVals);
	        const Matrix& outMat = tape[outVal.index.getIndex()].data;

	        std::ostringstream json;
	        json << std::setprecision(17)
	             << "{\"type\":\"subnetwork_graph\",\"name\":\"" << EscapeJSON(sub.name)
	             << "\",\"num_inputs\":" << dim
	             << ",\"rows\":" << totalPts
	             << ",\"cols\":" << (dim + 1)
	             << ",\"input_names\":[";
	        for (int d = 0; d < dim; ++d)
	        {
	            if (d > 0) json << ",";
	            json << "\"" << EscapeJSON(sub.argNames[d]) << "\"";
	        }
	        json << "],\"data\":[";
	        for (int p = 0; p < totalPts; ++p)
	        {
	            if (p > 0) json << ",";
	            for (int d = 0; d < dim; ++d) json << grid[d * totalPts + p] << ",";
	            json << outMat.getAt(0, p);
	        }
	        json << "]}\n";
	        std::cout << json.str() << std::flush;
	    }
	}
	
	std::string buildModelJSON() const
	{
		std::ostringstream json;
		json << std::setprecision(17);
		json << "{\"type\":\"model\",\"layers\":";
		appendLayersJSON(json, layers);

		json << ",\"trainable_constants\":{";
		bool firstParam = true;
		for (const auto& [name, val] : trainableParamValues)
		{
			if (!firstParam) json << ",";
			firstParam = false;
			json << "\"" << EscapeJSON(name) << "\":" << val;
		}
		json << "}";
		json << ",\"adaptive_data_weight\":" << adaptiveDataWeight;

		json << ",\"subnetworks\":{";
		for (size_t sIdx = 0; sIdx < subnetworks.size(); ++sIdx)
		{
			if (sIdx > 0) json << ",";
			const auto& sub = subnetworks[sIdx];
			json << "\"" << EscapeJSON(sub.name) << "\":{\"layers\":";
			appendLayersJSON(json, sub.layers);
			json << "}";
		}
		json << "}}\n";

		return json.str();
	}

	void printModelJSON() const
	{
		std::cout << buildModelJSON() << std::flush;
	}

	void saveModelJSON(const std::string& path) const
	{
		std::ofstream out(path);
		if (!out.is_open())
			throw std::runtime_error("Could not write model file: " + path);
		out << buildModelJSON();
	}

	void loadModelJSON(const std::string& jsonPath)
	{
		std::ifstream file(jsonPath);
		if (!file.is_open())
			throw std::runtime_error("Could not open model file: " + jsonPath);

		std::stringstream buffer;
		buffer << file.rdbuf();
		std::string src = buffer.str();

		auto skipWs = [&](size_t& p)
		{
			while (p < src.size() && std::isspace(static_cast<unsigned char>(src[p]))) ++p;
		};
		auto parseNumber = [&](size_t& p) -> double
		{
			skipWs(p);
			size_t end = p;
			while (end < src.size() && (std::isdigit(static_cast<unsigned char>(src[end])) || src[end] == '-' || src[end] == '+' || src[end] == '.' || src[end] == 'e' || src[end] == 'E'))
			{
				++end;
			}
			double val = std::stod(src.substr(p, end - p));
			p = end;
			return val;
		};
		auto parseDoubleArray = [&](size_t& p) -> std::vector<double>
		{
			std::vector<double> out;
			p = src.find('[', p);
			if (p == std::string::npos) return out;
			++p;
			while (p < src.size())
			{
				skipWs(p);
				if (src[p] == ']') { ++p; break; }
				if (src[p] == ',') { ++p; continue; }
				out.push_back(parseNumber(p));
			}
			return out;
		};
		auto findMatchingBrace = [&](size_t openPos) -> size_t
		{
			int depth = 0;
			bool inStr = false;
			for (size_t i = openPos; i < src.size(); ++i)
			{
				if (src[i] == '"' && (i == 0 || src[i - 1] != '\\')) inStr = !inStr;
				if (inStr) continue;
				if (src[i] == '{') ++depth;
				else if (src[i] == '}')
				{
					--depth;
					if (depth == 0) return i;
				}
			}
			return std::string::npos;
		};
		auto parseLayerArray = [&](size_t keyPos) -> std::vector<Layer>
		{
			std::vector<Layer> result;
			size_t pos = src.find('[', keyPos);
			if (pos == std::string::npos) return result;
			++pos;

			while (pos < src.size())
			{
				skipWs(pos);
				if (src[pos] == ']') { ++pos; break; }
				if (src[pos] == ',') { ++pos; continue; }
				if (src[pos] != '{') break;

				size_t objEnd = src.find('}', pos);
				if (objEnd == std::string::npos)
					throw std::runtime_error("Malformed layer object in model JSON.");
				std::string obj = src.substr(pos, objEnd - pos + 1);

				auto getFieldPos = [&](const std::string& key) -> size_t
				{
					size_t k = obj.find("\"" + key + "\"");
					if (k == std::string::npos)
						throw std::runtime_error("Missing layer field in model JSON: " + key);
					return pos + obj.find(':', k) + 1;
				};
				size_t pRows = getFieldPos("rows");
				int rows = static_cast<int>(parseNumber(pRows));
				size_t pCols = getFieldPos("cols");
				int cols = static_cast<int>(parseNumber(pCols));
				size_t pAct = getFieldPos("activation_mode");
				int actMode = static_cast<int>(parseNumber(pAct));
				size_t pOm = getFieldPos("omega0");
				double om0 = parseNumber(pOm);

				size_t pW = src.find("\"weights\"", pos);
				std::vector<double> wData = parseDoubleArray(pW);
				size_t pB = src.find("\"biases\"", pos);
				std::vector<double> bData = parseDoubleArray(pB);

				Layer layer;
				layer.setActivationMode(actMode);
				layer.setOmega0(om0);
				layer.setWeightsMatrix(Matrix(wData, rows, cols));
				layer.setBiasesVector(Matrix(bData, rows, 1));
				result.push_back(std::move(layer));

				pos = objEnd + 1;
			}
			return result;
		};

		size_t layersPos = src.find("\"layers\"");
		if (layersPos == std::string::npos)
			throw std::runtime_error("Missing 'layers' in model JSON.");
		layers = parseLayerArray(layersPos);

		trainableParamValues.clear();
		size_t tcPos = src.find("\"trainable_constants\"");
		if (tcPos != std::string::npos)
		{
			size_t braceStart = src.find('{', tcPos);
			size_t braceEnd = (braceStart != std::string::npos) ? findMatchingBrace(braceStart) : std::string::npos;
			if (braceStart != std::string::npos && braceEnd != std::string::npos)
			{
				size_t p = braceStart + 1;
				while (p < braceEnd)
				{
					size_t q1 = src.find('"', p);
					if (q1 == std::string::npos || q1 >= braceEnd) break;
					size_t q2 = src.find('"', q1 + 1);
					if (q2 == std::string::npos || q2 >= braceEnd) break;
					std::string name = src.substr(q1 + 1, q2 - q1 - 1);
					size_t colon = src.find(':', q2) + 1;
					trainableParamValues[name] = parseNumber(colon);
					p = colon;
				}
			}
		}

		size_t subPos = src.find("\"subnetworks\"");
		if (subPos != std::string::npos)
		{
			size_t subStart = src.find('{', subPos);
			size_t subEnd = (subStart != std::string::npos) ? findMatchingBrace(subStart) : std::string::npos;
			if (subStart != std::string::npos && subEnd != std::string::npos)
			{
				size_t p = subStart + 1;
				while (p < subEnd)
				{
					size_t q1 = src.find('"', p);
					if (q1 == std::string::npos || q1 >= subEnd) break;
					size_t q2 = src.find('"', q1 + 1);
					if (q2 == std::string::npos || q2 >= subEnd) break;
					std::string subName = src.substr(q1 + 1, q2 - q1 - 1);

					size_t objStart = src.find('{', q2 + 1);
					if (objStart == std::string::npos || objStart >= subEnd) break;
					size_t objEnd = findMatchingBrace(objStart);
					if (objEnd == std::string::npos || objEnd > subEnd)
						throw std::runtime_error("Malformed subnetwork entry in model JSON: " + subName);

					size_t subLayersKey = src.find("\"layers\"", objStart);
					if (subLayersKey != std::string::npos && subLayersKey < objEnd)
					{
						std::vector<Layer> loadedLayers = parseLayerArray(subLayersKey);
						for (auto& sub : subnetworks)
						{
							if (sub.name == subName)
							{
								sub.layers = std::move(loadedLayers);
								break;
							}
						}
					}
					p = objEnd + 1;
				}
			}
		}
		hasLoadedAdaptiveWeight = false;
		size_t adwPos = src.find("\"adaptive_data_weight\"");
		if (adwPos != std::string::npos)
		{
			size_t colon = src.find(':', adwPos);
			if (colon != std::string::npos)
			{
				size_t p = colon + 1;
				adaptiveDataWeight = parseNumber(p);
				hasLoadedAdaptiveWeight = true;
			}
		}
	}

	void setDataBatches(const std::vector<BoundaryBatch>& batches)
	{
		dataBatches = batches;
	}

	double computeUnweightedDataLossSum() const
	{
		double sum = 0.0;
		for (int dataLossIdx : graphCache.dataLossNodeIndices)
		{
			sum += tape[dataLossIdx].data.getAt(0, 0);
		}
		return sum;
	}

	Value computeDSLDataLoss(const Matrix& inputDiagonal, const Matrix& s)
	{
		dataWeights.assign(dataBatches.size(), 1.0);
		graphCache.dataLossNodeIndices.clear();
		graphCache.dataWeightNodeIndices.clear();

		Value totalDataLoss = CreateConstant(0.0);
		for (size_t bIdx = 0; bIdx < dataBatches.size(); ++bIdx)
		{
			const BoundaryBatch& batch = dataBatches[bIdx];
			int numDataPoints = batch.inputs.getColumns();
			if (numDataPoints <= 0) continue;

			Value dataIn = registerParam(batch.inputs);
			Value dataTarget = registerParam(batch.targets);

			Value dataOut = forwardConstrained(dataIn, inputDiagonal, s);
			Value pred = dataOut.extract_row(batch.functionIndex);

			int stopIdx = dataIn.index.getIndex() - 1;
			for (int d = 0; d < batch.derivativeOrder; ++d)
			{
				backwardfull(pred.index.getIndex(), stopIdx, true);
				int gradNodeIdx = tape[dataIn.index.getIndex()].gradient.index.getIndex();
				Value gradMatrixNode(gradNodeIdx);
				pred = extractPartial(gradMatrixNode, batch.derivativeAxis);
			}

			Value diff = pred - dataTarget;
			Value meanLoss = diff.pow(2.0).sum_cols().sum_rows() / static_cast<double>(numDataPoints);
			Value weightParam = registerParam(Matrix({dataWeights[bIdx]}, 1, 1));

			graphCache.dataLossNodeIndices.push_back(meanLoss.index.getIndex());
			graphCache.dataWeightNodeIndices.push_back(weightParam.index.getIndex());

			totalDataLoss = totalDataLoss + (weightParam * meanLoss);
		}

		return totalDataLoss;
	}
};