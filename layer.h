#pragma once

#include "files.h"
#include "math+.h"
#include "differential.h"
#include <vector>
#include <random>
#include <cmath>
class Layer
{
private:
	Matrix weights;
	Matrix biases;

	Value weightsVal;
	Value biasesVal;

	Vector preActivationCache;
	Vector postActivationCache;

	Matrix weightMomentum;
	Matrix weightVariance;
	Matrix biasMomentum;
	Matrix biasVariance;

	int activationMode = 0;
	double omeganaught = 1.0;

public:
	const Matrix& getWeights()
	{
		return weights;
	}
	const Matrix& getBiases()
	{
		return biases;
	}
	void SIREN_Init(std::vector<double>& initWeights, std::vector<double>& initBiases, int weightCount, bool isFirstLayer, std::mt19937* externalRng = nullptr)
	{
		double limit = isFirstLayer ? (1.0 / weightCount) : (std::sqrt(6.0 / weightCount) / omeganaught);

		std::mt19937 localGen;
		if (!externalRng)
		{
			std::random_device rd;
			localGen.seed(rd());
		}
		std::mt19937& gen = externalRng ? *externalRng : localGen;
		std::uniform_real_distribution<double> dis(-limit, limit);

		for (size_t i = 0; i < initWeights.size(); i++)
			initWeights[i] = dis(gen);
		for (size_t i = 0; i < initBiases.size(); i++)
			initBiases[i] = dis(gen);
	}
	void xavierUniform_Init(std::vector<double>& initWeights, std::vector<double>& initBiases, int nIn, int nOut, std::mt19937* externalRng = nullptr)
	{
		double limit = std::sqrt(6.0 / static_cast<double>(nIn + nOut));

		std::mt19937 localGen;
		if (!externalRng)
		{
			std::random_device rd;
			localGen.seed(rd());
		}
		std::mt19937& gen = externalRng ? *externalRng : localGen;
		std::uniform_real_distribution<double> dist(-limit, limit);

		for (size_t i = 0; i < static_cast<size_t>(nIn) * static_cast<size_t>(nOut); i++)
			initWeights[i] = dist(gen);
		for (size_t i = 0; i < initBiases.size(); i++)
			initBiases[i] = 0.0;
	}
	void xavierNormal_Init(std::vector<double>& initWeights, std::vector<double>& initBiases, int nIn, int nOut, std::mt19937* externalRng = nullptr)
	{
		double sigma = std::sqrt(2.0 / static_cast<double>(nIn + nOut));

		std::mt19937 localGen;
		if (!externalRng)
		{
			std::random_device rd;
			localGen.seed(rd());
		}
		std::mt19937& gen = externalRng ? *externalRng : localGen;
		std::normal_distribution<double> dist(0.0, sigma);

		for (size_t i = 0; i < static_cast<size_t>(nIn) * static_cast<size_t>(nOut); i++)
			initWeights[i] = dist(gen);
		for (size_t i = 0; i < initBiases.size(); i++)
			initBiases[i] = 0.0;
	}
	void SetupWeightAndBiases(int neuronCount, int weightCount, bool isFirstLayer = false, double omega0 = 1.0, std::mt19937* externalRng = nullptr)
	{
		omeganaught = omega0;
		std::vector<double> initWeights(neuronCount * weightCount);
		std::vector<double> initBiases(neuronCount);

		if (activationMode == 1) SIREN_Init(initWeights, initBiases, weightCount, isFirstLayer, externalRng);
		else if (activationMode == 2 || activationMode == 0) xavierUniform_Init(initWeights, initBiases, weightCount, neuronCount, externalRng);

		weights.setMatrix(initWeights, neuronCount, weightCount);
		biases.setMatrix(initBiases, neuronCount, 1);

		weightMomentum.setMatrix(std::vector<double>(neuronCount * weightCount, 0), neuronCount, weightCount);
		weightVariance.setMatrix(std::vector<double>(neuronCount * weightCount, 0), neuronCount, weightCount);
		biasMomentum.setMatrix(std::vector<double>(neuronCount, 0), neuronCount, 1);
		biasVariance.setMatrix(std::vector<double>(neuronCount, 0), neuronCount, 1);
	}
	void PrepareForBatch()
	{
		weightsVal = registerParam(weights);
		biasesVal = registerParam(biases);
	}
	int getWeightsNodeIndex() const { return weightsVal.index.getIndex();}
	int getBiasesNodeIndex() const { return biasesVal.index.getIndex();}

	Value forward(const Value& input)
	{
		Value preBias = weightsVal.matmul(input);

		Value preAct = preBias + biasesVal;
		if (activationMode == 1)
		{
			return (preAct * omeganaught).sin();
		}
		else if (activationMode == 2)
		{
			return preAct.tanh();
		}

		return preAct;
		
	}

	Matrix& getWeightGradient() { return tape[tape[weightsVal.index.getIndex()].gradient.index.getIndex()].data; }
	Matrix& getBiasesGradient() { return tape[tape[biasesVal.index.getIndex()].gradient.index.getIndex()].data; }
	Matrix& getWeightsData() { return weights; }
	Matrix& getBiasesData() { return biases; }



	void setActivationMode(int in)
	{
		activationMode = in;
	}
	int getActivationMode() const
	{
		return activationMode;
	}
	void print()
	{
		weights.printMatrix();
	}
	Vector getPreActivationCache()
	{
		return Vector(preActivationCache);
	}
	Vector getPostActivationCache()
	{
		return Vector(postActivationCache);
	}

	/*void learn(Matrix dLdWl, Vector dLdbl, double learningRate)
	{
		std::vector<double> weightMat = weights.getMatrixData();
		std::vector<double> biasVect = biases.getVector();
		for (int i = 0; i < weights.getRows(); i++)
		{
			for (int j = 0; j < weights.getColumns(); j++)
			{
				weightMat[i * weights.getColumns() + j] = weights.getAt(i, j) - learningRate * dLdWl.getAt(i, j);
			}
			biasVect[i] = biasVect[i] - learningRate * dLdbl.getVector()[i];
		}
		weights.setMatrix(weightMat, weights.getRows(), weights.getColumns());
		biases.setVector(biasVect);
	}*/


	void saveMatriciesAsBinary(const std::string& folderName, const std::string& versionName, int layerIndex)
	{
		Matrix wMat = getWeights();
		Matrix bMat = getBiases();

		saveMatrixToStorage(folderName, versionName, "Layer " + std::to_string(layerIndex) + " Weights", wMat);
		saveMatrixToStorage(folderName, versionName, "Layer " + std::to_string(layerIndex) + " Biases", bMat);
	}
	void setWeightsMatrix(const Matrix& m)
	{
		weights.setMatrix(m);
	}
	void setBiasesVector(const Matrix& biasVect)
	{
		biases.setMatrix(biasVect);
	}
	void loadMatriciesFromBinary(const std::string& folderName, const std::string& versionName, int layerIndex)
	{
		Matrix wMat;
		Matrix bMat;
		wMat = loadFromStorage(folderName, versionName, "Layer " + std::to_string(layerIndex) + " Weights", getWeights().getRows(), getWeights().getColumns());
		bMat = loadFromStorage(folderName, versionName, "Layer " + std::to_string(layerIndex) + " Biases", getBiases().getRows(), 1);

		setWeightsMatrix(wMat);
		setBiasesVector(bMat);
	}

	void Adam(int t, double currentAlpha, const Matrix& dwMat, const Matrix& dbMat)
	{
		if (!dwMat.mat.allFinite() || !dbMat.mat.allFinite()) return;
		
		const double maxGradNorm = 50.0;
		double dwNorm = dwMat.mat.norm();
		double dbNorm = dbMat.mat.norm();
		RowMajorMatrix dw = (dwNorm > maxGradNorm) ? (dwMat.mat * (maxGradNorm / dwNorm)) : dwMat.mat;
    	RowMajorMatrix db = (dbNorm > maxGradNorm) ? (dbMat.mat * (maxGradNorm / dbNorm)) : dbMat.mat;

		double b1Corr = 1.0 - pow(beta1, t);
		double b2Corr = 1.0 - pow(beta2, t);
		
		weightMomentum.mat = beta1 * weightMomentum.mat + (1.0 - beta1) * dw;
		weightVariance.mat = beta2 * weightVariance.mat.array() + (1.0 - beta2) * dw.array().square();
		weights.mat.array() -= currentAlpha * (weightMomentum.mat.array() / b1Corr) / ((weightVariance.mat.array() / b2Corr).sqrt() + epsilon);

		biasMomentum.mat = beta1 * biasMomentum.mat + (1.0 - beta1) * db;
		biasVariance.mat = beta2 * biasVariance.mat.array() + (1.0 - beta2) * db.array().square();
		biases.mat.array() -= currentAlpha * (biasMomentum.mat.array() / b1Corr) / ((biasVariance.mat.array() / b2Corr).sqrt() + epsilon);
	}
	double getOmega0() const {return omeganaught;}
	void setOmega0(double w) { omeganaught = w;}
	const Matrix& getWeights() const {return weights;}
	const Matrix& getBiases() const {return biases;}
};
