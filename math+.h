#pragma once
#include <cmath>
#include "matrix.h"
#include "differential.h"

const static double alpha = .001;//learning rate
const static double minAlpha = 1e-5;
const static double maxAlpha = 3e-3;
const static double beta1 = 0.9;//decay rate for momentum
const static double beta2 = 0.999;//decay rate for squared gradients (used for braking)
const static double epsilon = 1e-8;
const static double epsilonnaught = 1.0;
const static double pi = 3.14159265;

Value loss(Value prediction, Value target)
{
	Value difference = prediction - target;
	Value squared = difference.pow(2);
	return squared;
}

double lossDerivative(double prediction, double target)
{
	return 2 * (prediction - target);
}

double ReluDerivative(double x)
{
	if (x > 0)
		return 1;
	return 0;
}


Value generateTestTarget(const Value& input)
{
	Value answer = input.sin() * input.cos();
	return answer;
}

Vector generateNumberTestTarget(int in)
{
	std::vector<double> outVect(10, 0);
	outVect[in] = 1;
	return Vector(outVect);
}

Matrix Density(Matrix input, double totalCharge, double actualRadius)
{
    int numPoints = input.getColumns();
    std::vector<double> densities(numPoints, 0.0);
    double initialDensity = totalCharge / ((4.0/3.0)*pi*actualRadius*actualRadius*actualRadius);
    
    for (int p = 0; p < numPoints; p++)
    {
        double squareRadius = 0.0;
        for (int dim = 0; dim < input.getRows(); dim++)
        {
            double val = input.getAt(dim, p);
            squareRadius += val*val;
        }
        double radius = std::sqrt(squareRadius);
        if (radius <= actualRadius)
        {
            densities[p] =  -initialDensity / epsilonnaught;
        }
    }
    
    return Matrix(densities, 1, numPoints);
}
double Boundary(Matrix input, double totalCharge, double actualRadius)
{
    double radius = std::sqrt(MultiplyMatrix(input, Transpose(input)).getAt(0, 0));
    double initialDensity = totalCharge / ((4.0/3.0)*pi*actualRadius*actualRadius*actualRadius);
    double V = (initialDensity * actualRadius * actualRadius * actualRadius) / (3 * epsilonnaught * radius);
    return V;
}

double ExactValue(Matrix input, double totalCharge, double actualRadius)
{
    double radius = std::sqrt(MultiplyMatrix(input, Transpose(input)).getAt(0, 0));
    double initialDensity = totalCharge / ((4.0/3.0)*pi*actualRadius*actualRadius*actualRadius);
    if (radius <= actualRadius)
    {
        return (initialDensity / (6*epsilonnaught)) * (3 * actualRadius * actualRadius - radius * radius);
    }
    return (initialDensity * actualRadius * actualRadius * actualRadius) / (3 * epsilonnaught * radius);
}

double ExactEFieldMag(const Matrix& input, double totalCharge, double actualRadius)
{
    double radius = std::sqrt(MultiplyMatrix(input, Transpose(input)).getAt(0, 0));
    double initialDensity = totalCharge / ((4.0/3.0) * pi * std::pow(actualRadius, 3));

    if (radius <= actualRadius)
    {
        return (initialDensity * radius) / (3.0 * epsilonnaught);
    }
    return (initialDensity * std::pow(actualRadius, 3)) / (3.0 * epsilonnaught * radius * radius);
}