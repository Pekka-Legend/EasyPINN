#include <iostream>
#include <vector>
#include <string>
#include <chrono>
#include <iomanip>
#include <tuple>
#include <map>
#include <algorithm>
#include <stdexcept>
#include <deque>

#include "lexer.h"
#include "parser.h"
#include "languagefiles.h"
#include "matrix.h"
#include "layer.h"
#include "network.h"
#include "domain.h"
#include "csv_data.h"

std::vector<BoundaryBatch> BuildBatchesFromSpecs(
	std::vector<BoundarySpec>& specsList,
	const ProblemConfig& config,
	int numInputs,
	int edgeSteps,
	bool deduplicatePoints)
{
	using BoundaryKey = std::tuple<int, int, int>;
	std::map<BoundaryKey, std::vector<const BoundarySpec*>> grouped;

	for (auto& spec : specsList)
	{
		if (static_cast<int>(spec.axes.size()) != numInputs)
		{
			throw std::runtime_error("Condition has incorrect input dimension.");
		}

		for (int d = 0; d < numInputs; ++d)
		{
			if (spec.axes[d].isWildcard)
			{
				const auto& domainBounds = config.inputBounds.at(config.inputNames[d]);
				spec.axes[d].minVal = domainBounds.first;
				spec.axes[d].maxVal = domainBounds.second;
			}
		}

		auto functionIt = std::find(config.outputNames.begin(), config.outputNames.end(), spec.functionName);
		if (functionIt == config.outputNames.end())
		{
			throw std::runtime_error("Unknown output function: " + spec.functionName);
		}
		int functionIndex = static_cast<int>(std::distance(config.outputNames.begin(), functionIt));

		int derivativeAxis = -1;
		if (spec.derivativeOrder > 0)
		{
			auto axisIt = std::find(config.inputNames.begin(), config.inputNames.end(), spec.inputVar);
			if (axisIt == config.inputNames.end())
			{
				throw std::runtime_error("Unknown derivative variable: " + spec.inputVar);
			}
			derivativeAxis = static_cast<int>(std::distance(config.inputNames.begin(), axisIt));
		}

		BoundaryKey key = {functionIndex, spec.derivativeOrder, derivativeAxis};
		grouped[key].push_back(&spec);
	}

	std::vector<BoundaryBatch> batches;
	for (const auto& [key, specs] : grouped)
	{
		auto [functionIndex, order, axis] = key;
		BoundaryBatch batch;
		batch.functionIndex = functionIndex;
		batch.derivativeOrder = order;
		batch.derivativeAxis = axis;

		std::vector<std::vector<double>> points;
		std::vector<double> targets;

		for (const BoundarySpec* spec : specs)
		{
			std::vector<int> axisCounts(numInputs, 1);
			int totalSpecPoints = 1;
			for (int d = 0; d < numInputs; ++d)
			{
				bool hasSpan = spec->axes[d].isRange && std::abs(spec->axes[d].maxVal - spec->axes[d].minVal) > 1e-12;
				axisCounts[d] = hasSpan ? edgeSteps : 1;
				totalSpecPoints *= axisCounts[d];
			}

			std::vector<int> idx(numInputs, 0);
			for (int p = 0; p < totalSpecPoints; ++p)
			{
				std::vector<double> pt(numInputs, 0.0);
				for (int d = 0; d < numInputs; ++d)
				{
					if (axisCounts[d] == 1)
					{
						pt[d] = spec->axes[d].minVal;
					}
					else
					{
						double t = static_cast<double>(idx[d]) / static_cast<double>(axisCounts[d] - 1);
						pt[d] = spec->axes[d].minVal + t * (spec->axes[d].maxVal - spec->axes[d].minVal);
					}
				}

				bool isDuplicate = false;
				if (deduplicatePoints)
				{
					for (const auto& existing : points)
					{
						double distSq = 0.0;
						for (int d = 0; d < numInputs; ++d)
						{
							double diff = existing[d] - pt[d];
							distSq += diff * diff;
						}
						if (distSq < 1e-18)
						{
							isDuplicate = true;
							break;
						}
					}
				}

				if (!isDuplicate)
				{
					for (int d = 0; d < numInputs; ++d)
					{
						environment[config.inputNames[d]] = pt[d];
					}
					double targetVal = GetNumericValue(spec->targetExpr->evaluate());
					points.push_back(std::move(pt));
					targets.push_back(targetVal);
				}

				for (int d = numInputs - 1; d >= 0; --d)
				{
					idx[d]++;
					if (idx[d] < axisCounts[d]) break;
					idx[d] = 0;
				}
			}
		}

		int numPoints = static_cast<int>(points.size());
		std::vector<double> inputData(numInputs * numPoints, 0.0);
		for (int p = 0; p < numPoints; ++p)
		{
			for (int d = 0; d < numInputs; ++d)
			{
				inputData[d * numPoints + p] = points[p][d];
			}
		}

		batch.inputs = Matrix(inputData, numInputs, numPoints);
		batch.targets = Matrix(targets, 1, numPoints);
		batches.push_back(std::move(batch));
	}

	return batches;
}

int main(int argc, char* argv[])
{
	if (argc < 2)
	{
		std::cerr << "RUNTIME ERROR (Line 0) - No physics file specified.\n";
		return 1;
	}

	try
	{
		std::string physicsFile = argv[1];

		std::setvbuf(stdout, nullptr, _IONBF, 0);
		InitializeTape();
		InitializeBuiltins();
		const bool isEvalMode = (argc >= 4 && std::string(argv[2]) == "--eval");
		std::string savePreLbfgsPath;
		std::string saveModelPath;
		std::string lbfgsFromPath;
		bool noGrid = false;

		if (!isEvalMode)
		{
			for (int i = 2; i < argc; ++i)
			{
				std::string arg = argv[i];
				if (arg == "--save-pre-lbfgs" && i + 1 < argc) savePreLbfgsPath = argv[++i];
				else if (arg == "--save-model" && i + 1 < argc) saveModelPath = argv[++i];
				else if (arg == "--lbfgs-from" && i + 1 < argc) lbfgsFromPath = argv[++i];
				else if (arg == "--no-grid") noGrid = true;
				else std::cerr << "WARNING - Unknown CLI flag '" << arg << "' (ignored).\n";
			}
		}
		std::vector<std::string> fileLines = ReadFromFile(physicsFile);
		std::vector<Token> tokens;
		std::vector<CsvData::LineEntry> csvLines;
		bool inCsvSection = false;

		auto extractSectionHeader = [](const std::string& line) -> std::string {
		    std::string s = CsvData::trim(line);
		    size_t hashPos = s.find('#');
		    size_t slashPos = s.find("//");
		    size_t cut = std::min(hashPos, slashPos);
		    if (cut != std::string::npos) s = CsvData::trim(s.substr(0, cut));
		    return s;
		};

		auto isKnownHeader = [](const std::string& h) {
		    return h == "CONSTANTS:" || h == "INPUTS:" || h == "OUTPUTS:" ||
		           h == "VECTOR_FIELDS:" || h == "DIFFERENTIAL_EQUATIONS:" ||
		           h == "BOUNDARY_CONDITIONS:" || h == "BOUNDARY_POINTS:" ||
		           h == "DATA:" || h == "CSV_DATA:" || h == "SUBNETWORKS:" ||
		           h == "NETWORK_VARIABLES:";
		};

		for (size_t i = 0; i < fileLines.size(); i++)
		{
		    std::string headerCheck = extractSectionHeader(fileLines[i]);
		    if (isKnownHeader(headerCheck))
		    {
		        inCsvSection = (headerCheck == "CSV_DATA:");
		        if (inCsvSection) continue;
		    }
		
		    if (inCsvSection)
		    {
		        std::string stripped = CsvData::trim(fileLines[i]);
		        if (stripped.empty() || stripped[0] == '#' || stripped.rfind("//", 0) == 0)
		            continue;
		        csvLines.push_back({static_cast<int>(i + 1), fileLines[i]});
		        continue;
		    }
		
		    std::vector<Token> lineTokens = TokenizeLine(fileLines[i], static_cast<int>(i + 1));
		    tokens.insert(tokens.end(), lineTokens.begin(), lineTokens.end());
		}

		ProblemConfig config = ParseProblemDefinition(tokens);

		int numInputs = config.inputNames.size();
		int numOutputs = config.outputNames.size();
		int numPoints = config.pointsPerBatch;

		Domain domain(numInputs);
		if (config.seed >= 0)
		{
			domain.setSeed(static_cast<uint64_t>(config.seed));
		}
		for (int i = 0; i < numInputs; i++)
		{
			auto bounds = config.inputBounds[config.inputNames[i]];
			domain.setAxis(i, bounds.first, bounds.second, config.pointsPerBatch);
		}
		Matrix collocationPoints = domain.generateRandom(numPoints);

		Network network;
		std::vector<Layer> layers;
		int currentInputs = numInputs;
		for (size_t i = 0; i < config.hiddenLayers.size(); i++)
		{
			Layer l;
			bool isFirst = (i == 0);
			double om0 = config.omega0;
			l.setActivationMode(config.activationMode);
			l.SetupWeightAndBiases(config.hiddenLayers[i], currentInputs, isFirst, om0, &domain.getRng());
			layers.push_back(l);
			currentInputs = config.hiddenLayers[i];
		}
		Layer outputLayer;
		outputLayer.setActivationMode(0);
		outputLayer.SetupWeightAndBiases(numOutputs, currentInputs, false, 1.0, &domain.getRng());
		if (config.activationMode == 1 && config.omega0 > 1.0)
		{
			Matrix w = outputLayer.getWeights();
			w.multiplyScalarInPlace(1.0/config.omega0);
			outputLayer.setWeightsMatrix(w);
		}
		layers.push_back(outputLayer);

		network.setLayers(layers);

		std::vector<Subnetwork> builtSubnetworks;
		for (const auto& spec : config.subnetworks)
		{
		    Subnetwork sub;
		    sub.name = spec.name;
		    sub.argNames = spec.argNames;
		    sub.inputBounds = spec.inputBounds;
		
		    int subIn = static_cast<int>(spec.argNames.size());
		    Domain subDomain(subIn);
		    for (int d = 0; d < subIn; ++d)
		        subDomain.setAxis(d, spec.inputBounds[d].first, spec.inputBounds[d].second, 2);
		    sub.inputDiagonal = subDomain.inputDiagonal();
		    sub.s = subDomain.s();
		
		    int curIn = subIn;
		    for (int h = 0; h < config.subnetworkHiddenLayers; ++h)
		    {
		        Layer l;
		        l.setActivationMode(config.subnetworkActivationMode);
		        l.SetupWeightAndBiases(config.subnetworkNeuronsPerLayer, curIn, h == 0, config.omega0, &domain.getRng());
		        sub.layers.push_back(l);
		        curIn = config.subnetworkNeuronsPerLayer;
		    }
		    Layer outL;
		    outL.setActivationMode(0);
		    outL.SetupWeightAndBiases(1, curIn, false, 1.0, &domain.getRng());
		    sub.layers.push_back(outL);
		
		    builtSubnetworks.push_back(std::move(sub));
		}
		network.setSubnetworks(std::move(builtSubnetworks));

		int edgeSteps = std::max(2, config.boundaryPointsPerEdge);
		std::vector<BoundaryBatch> boundaryBatches = BuildBatchesFromSpecs(config.boundarySpecs, config, numInputs, edgeSteps, true);
		std::vector<BoundaryBatch> dataBatches = BuildBatchesFromSpecs(config.dataSpecs, config, numInputs, edgeSteps, false);
		if (!isEvalMode && !csvLines.empty())
		{
		    auto csvBatches = CsvData::LoadCsvDataBatches(csvLines, physicsFile, config);
		    dataBatches.insert(dataBatches.end(), csvBatches.begin(), csvBatches.end());
		}

		int maxEpochs = config.maxEpochs;
		auto start = std::chrono::steady_clock::now();
		bool doneRAR = false;
		Matrix inputDiagonal = domain.inputDiagonal();
		Matrix s = domain.s();

		if (!boundaryBatches.empty())
		{
			BoundaryConnection bc(numInputs, numOutputs, boundaryBatches, inputDiagonal, s, config.rbfGamma);
			network.setBoundaryConnection(bc);
		}
		if (!dataBatches.empty())
		{
			network.setDataBatches(dataBatches);
		}

		if (isEvalMode)
		{
			std::string modelJsonPath = argv[3];
			if (argc < 4 + numInputs)
			{
				std::cerr << "RUNTIME ERROR (Line 0) - Expected " << numInputs << " coordinates for --eval.\n";
				return 1;
			}
			network.loadModelJSON(modelJsonPath);

			std::vector<double> coords(numInputs);
			for (int d = 0; d < numInputs; ++d)
			{
				coords[d] = std::stod(argv[4+d]);
			}

			Matrix queryMat(coords, numInputs, 1);
			GraphOptions options;
			options.gradient = true;
			options.hessian = config.includeHessian;
			options.laplacian = config.includeLaplacian;
			options.divergence = true;
			options.curl = true;

			GraphData graph = EvaluateGraph(network, domain, config, options, &queryMat);
			printGraphJSON(graph, config);
			return 0;
		}

		std::cout << std::setprecision(17);
		int rarStart = (config.radStart > 0.0)
		    ? std::max(1, static_cast<int>(std::round(maxEpochs * config.radStart)))
		    : (maxEpochs + 1);
		Matrix validationPoints = domain.generateRandom(numPoints);

		auto lastReportTime = std::chrono::steady_clock::now();
		int lastReportEpoch = 0;

		double regularStepEma = 0.0;   // Normal epoch: train() + (random sampling if pre-RAR)
		bool hasRegularStep = false;
		double periodic10Ema = 0.0;    // Extra spike on multiples of 10 (val + loss rebalance + post-RAR RAD)
		bool hasPeriodic10 = false;
		double rarFirstCallSec = 0.0;  // Measured on epoch == rarStart
		double valStepEma = 0.0;
		bool hasValStep = false;

		const int warmupEpochs = dataBatches.empty()
			? 0
			: static_cast<int>(std::round(maxEpochs * config.dataWarmupFraction));
		const int effectiveRarStart = (rarStart <= maxEpochs)
			? std::max(rarStart, warmupEpochs + 1)
			: (maxEpochs + 1);
		const size_t totalLossTerms = config.equationAsts.size() + dataBatches.size();
		const bool hasMultiLossRebalance = (config.equationAsts.size() > 1) || (dataBatches.size() > 1);


		Matrix lbfgsPoints = collocationPoints;
		if (!lbfgsFromPath.empty())
		{
			network.loadModelJSON(lbfgsFromPath);
			lbfgsPoints = config.lbfgsFreshUniform ? domain.generateRandom(numPoints) : collocationPoints;
			network.compileGraph(lbfgsPoints, config, inputDiagonal, s, true);
			std::cerr << "[checkpoint] loaded " << lbfgsFromPath << " (skipping Adam)\n";
		}
		else
		{
			for (int epoch = 1; epoch <= maxEpochs; epoch++)
			{
				auto epochStart = std::chrono::steady_clock::now();
				network.train(collocationPoints, config, epoch, inputDiagonal, s);

				bool inDataWarmup = (epoch <= warmupEpochs);
				bool rarActive = (epoch >= effectiveRarStart);
				bool didRarResample = false;

				if (!rarActive)
				{
					if (!config.fixedCollocation && !inDataWarmup)
					{
						collocationPoints = domain.generateRandom(numPoints);
					}
				}
				else if (epoch == effectiveRarStart || epoch % config.rarInterval == 0)
				{
					auto rarBegin = std::chrono::steady_clock::now();
					collocationPoints = domain.generateRARGrid(network, config, numPoints);
					rarFirstCallSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - rarBegin).count();
					didRarResample = true;
				}

				double stepSec = std::max(1e-7, std::chrono::duration<double>(std::chrono::steady_clock::now() - epochStart).count());
				bool isPeriodic10 = (epoch % 10 == 0);

				// Reset step EMAs when transitioning into RAR so post-RAR timing adapts immediately
				if (epoch == effectiveRarStart && epoch > 1)
				{
					hasRegularStep = false;
					hasPeriodic10 = false;
				}

				// Measure normal steps (skip epoch 1 compilation and periodic spike epochs)
				if (epoch > 1 && !isPeriodic10 && !(didRarResample && epoch == effectiveRarStart))
				{
					regularStepEma = hasRegularStep ? (0.85 * regularStepEma + 0.15 * stepSec) : stepSec;
					hasRegularStep = true;
				}
				else if (epoch > 1 && isPeriodic10 && hasRegularStep)
				{
					// Captures rebalance + post-RAR RAD resampling overhead inside train()/loop
					double spike = std::max(0.0, stepSec - regularStepEma);
					periodic10Ema = hasPeriodic10 ? (0.80 * periodic10Ema + 0.20 * spike) : spike;
					hasPeriodic10 = true;
				}

				// Report on epoch 1, epoch 2 (first clean post-compile step), every 10 epochs, and final epoch
				if (epoch == 1 || epoch == 2 || isPeriodic10 || epoch == maxEpochs)
				{
					auto valStart = std::chrono::steady_clock::now();
					double valPhysicsLoss = network.evaluateValidationLoss(validationPoints);
					auto valEnd = std::chrono::steady_clock::now();

					double valSec = std::chrono::duration<double>(valEnd - valStart).count();
					valStepEma = hasValStep ? (0.85 * valStepEma + 0.15 * valSec) : valSec;
					hasValStep = true;

					double reportElapsed = std::chrono::duration<double>(valEnd - lastReportTime).count();
					int epochsSinceReport = epoch - lastReportEpoch;
					double epochsPerSec = (epoch > 1 && reportElapsed > 1e-9 && epochsSinceReport > 0)
						? (static_cast<double>(epochsSinceReport) / reportElapsed)
						: (1.0 / std::max(1e-6, hasRegularStep ? regularStepEma : stepSec));

					lastReportTime = valEnd;
					lastReportEpoch = epoch;

					int remainingEpochs = maxEpochs - epoch;
					int remainingTens = (maxEpochs / 10) - (epoch / 10);
					int remainingValCalls = remainingTens + ((maxEpochs % 10 != 0 && epoch < maxEpochs) ? 1 : 0);

					double effRegular = hasRegularStep ? regularStepEma : std::max(1e-6, 2.5 * valStepEma);
					double estRebalance = hasMultiLossRebalance ? (0.4 * totalLossTerms * effRegular) : 0.0;

					int candidateCount = std::max(numPoints * config.rarCandidateMultiplier, config.rarMinCandidates);
					double candidateRatio = static_cast<double>(candidateCount) / static_cast<double>(std::max(1, numPoints));
					double estRarPerCall = (rarFirstCallSec > 0.0) ? rarFirstCallSec : (candidateRatio * valStepEma);

					double etaSeconds = 0.0;
					if (rarActive)
					{
						// periodic10Ema already includes both rebalance and RAR resampling on multiples of 10
						double effPeriodic = hasPeriodic10 ? periodic10Ema : (estRebalance + estRarPerCall);
						etaSeconds = remainingEpochs * effRegular
						           + remainingTens * effPeriodic
						           + remainingValCalls * valStepEma;
					}
					else
					{
						int remainingRarCalls = 0;
						if (effectiveRarStart <= maxEpochs)
						{
							remainingRarCalls = 1 + ((maxEpochs / config.rarInterval) - (effectiveRarStart / config.rarInterval));
							if (effectiveRarStart % config.rarInterval == 0) remainingRarCalls -= 1; // avoid double-counting rarStart
						}
						double effPeriodic = hasPeriodic10 ? periodic10Ema : estRebalance;
						etaSeconds = remainingEpochs * effRegular
						           + remainingTens * effPeriodic
						           + remainingRarCalls * estRarPerCall
						           + remainingValCalls * valStepEma;
					}

					std::cout
						<< "{\"type\":\"progress\","
						<< "\"epoch\":" << epoch << ","
						<< "\"max_epochs\":" << maxEpochs << ","
						<< "\"rar_active\":" << (rarActive ? "true" : "false") << ","
						<< "\"epochs_per_sec\":" << epochsPerSec << ","
						<< "\"eta_seconds\":" << etaSeconds << ","
						<< "\"learning_rate\":" << network.getCurrentLearningRate() << ","
						<< "\"boundary_loss\":" << network.getCurrentBoundaryLoss() << ","
						<< "\"physics_loss\":" << network.getCurrentPhysicsLoss() << ","
						<< "\"val_physics_loss\":" << valPhysicsLoss
						<< "}\n" << std::flush;
				}
			}

			if (!savePreLbfgsPath.empty())
			{
				network.saveModelJSON(savePreLbfgsPath);
				std::cerr << "[checkpoint] saved pre-LBFGS model to " << savePreLbfgsPath << "\n";
			}
			if (config.lbfgsFreshUniform && config.lbfgsSteps > 0)
			{
				lbfgsPoints = domain.generateRandom(numPoints);
			}
		}

		if (config.lbfgsSteps > 0)
		{
			network.runLBFGS(lbfgsPoints, config, &validationPoints);
			double finalValLoss = network.evaluateValidationLoss(validationPoints);
			std::cout
				<< "{\"type\":\"progress\","
				<< "\"epoch\":" << (maxEpochs + config.lbfgsSteps) << ","
				<< "\"max_epochs\":" << (maxEpochs + config.lbfgsSteps) << ","
				<< "\"rar_active\":true,"
				<< "\"epochs_per_sec\":0,"
				<< "\"eta_seconds\":0,"
				<< "\"learning_rate\":0,"
				<< "\"boundary_loss\":" << network.getCurrentBoundaryLoss() << ","
				<< "\"physics_loss\":" << network.getCurrentPhysicsLoss() << ","
				<< "\"val_physics_loss\":" << finalValLoss
				<< "}\n" << std::flush;
		}

		Domain testDomain(numInputs);
		int targetPoints = (numInputs == 3) ? 27000 : 4000;
		int stepsPerAxis = std::max(1, static_cast<int>(std::round(std::pow(targetPoints, 1.0 / numInputs))));		for (int i = 0; i < numInputs; i++)
		{
			auto bounds = config.inputBounds[config.inputNames[i]];
			testDomain.setAxis(i, bounds.first, bounds.second, stepsPerAxis);
		}

		std::cout << "{\"type\":\"complete\"}\n" << std::flush;
		if (!noGrid)
		{
			Domain testDomain(numInputs);
			int targetPoints = (config.evalGridPoints > 0)
				? config.evalGridPoints
				: ((numInputs == 3) ? 27000 : 4000);
			int stepsPerAxis = std::max(1, static_cast<int>(std::round(std::pow(targetPoints, 1.0 / numInputs))));
			for (int i = 0; i < numInputs; i++)
			{
				auto bounds = config.inputBounds[config.inputNames[i]];
				testDomain.setAxis(i, bounds.first, bounds.second, stepsPerAxis);
			}
			TestNetwork(network, testDomain, config, config.includeHessian, config.includeLaplacian);
		}
		network.printSubnetworkGraphsJSON();
		network.printModelJSON();
		if (!saveModelPath.empty())
		{
			network.saveModelJSON(saveModelPath);
			std::cerr << "[checkpoint] saved final model to " << saveModelPath << "\n";
		}
		return 0;
	}
	catch (const CsvData::LineError& e)
	{
	    std::cerr << "RUNTIME ERROR (Line " << e.lineNum << ") - " << e.what() << "\n";
	    return 1;
	}
	catch (const std::exception& e)
	{
		std::cerr << "RUNTIME ERROR (Line 0) - " << e.what() << "\n";
		return 1;
	}
}