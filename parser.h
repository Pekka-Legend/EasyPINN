#pragma once

#include <string>
#include <iostream>
#include <vector>
#include <variant>
#include <unordered_map>
#include <memory>
#include <functional>
#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <unordered_set>
#include "error.h"
#include "differential.h"
#include "calculus.h"
#include "lexer.h"


using LanguageValue = std::variant<int, double, std::string, bool, Value>;

using VariantDictionary = std::unordered_map<std::string, LanguageValue>;

VariantDictionary environment;
std::unordered_map<std::string, std::vector<int>> vectorFieldAxes;

using BuiltInFunction = std::function<LanguageValue(const std::vector<LanguageValue>&)>;

using SubnetworkEvaluator = std::function<Value(const std::vector<Value>&)>;
inline std::unordered_map<std::string, SubnetworkEvaluator> subnetworkEvaluators;

std::unordered_map<std::string, BuiltInFunction> builtins;

void InitializeBuiltins()
{
	environment["pi"] = 3.14159265358979323846;
	environment["e"] = 2.71828182845904523536;
	environment["G"] = 6.67430e-11;
	environment["epsilon0"] = 8.8541878188e-12;
}

enum SectionState
{
	SEC_NONE,
	SEC_CONSTANTS,
	SEC_INPUTS,
	SEC_OUTPUTS,
	SEC_EQUATIONS,
	SEC_VECTORFIELDS,
	SEC_NETWORKVARS,
	SEC_BOUNDARIES,
	SEC_DATA,
	SEC_SUBNETWORKS
};

class ASTNode
{
public:
	virtual LanguageValue evaluate()
	{
		return 0;
	}

	virtual ~ASTNode() = default;
};

class Expression : public ASTNode
{

};

struct VectorField
{
	std::string name;
	std::vector<std::string> components;
	std::vector<int> axes;
};

struct SubnetworkSpec
{
	std::string name;
	std::vector<std::string> argNames;
	std::vector<std::pair<double, double>> inputBounds;
};

struct BoundaryAxisSpec
{
	bool isRange = false;
	bool isWildcard = false;
	double minVal = 0.0;
	double maxVal = 0.0;
};

struct BoundarySpec
{
	std::string functionName;
	std::string inputVar;
	std::vector<BoundaryAxisSpec> axes;
	std::unique_ptr<Expression> targetExpr;
	int derivativeOrder = 0;
	int lineNum = 0;
};
struct ProblemConfig 
{
	std::unordered_map<std::string, double> constants;
	std::unordered_map<std::string, double> trainableConstants;
	std::unordered_map<std::string, std::pair<double, double>> inputBounds;
	std::vector<std::string> inputNames;
	std::vector<std::string> outputNames;
	std::unordered_map<std::string, std::vector<std::string>> outputDependencies;
	std::vector<std::unique_ptr<Expression>> equationAsts;
	std::vector<VectorField> vectorFields;

	int pointsPerBatch = 100;
	int boundaryPointsPerEdge = 15;
	int maxEpochs = 500;
	std::vector<int> hiddenLayers = {32, 32};
	double omega0 = 1.0;
	int activationMode = 1;
	double rbfGamma = 1.0;
	double trainableConstantLr = .02;
	double learningRate = .05;
	double minLr = 1e-5;
	double radStart = 0.5;
	double trainableConstantStart = 0.0; 
	double dataWarmupFraction = 0.15;    // Stage 1: PDE weight = 0 (data-only pretrain)
	double pdeRampFraction = 0.10;       // Linear ramp from 0.01 -> 1.0 after warm-up
	double dataWeight = 10.0;            // Fixed anchor multiplier for data loss
	bool fixedCollocation = true;        // Hold collocation points fixed pre-RAD
	int lbfgsSteps = 200;                // Stage 3: full-batch L-BFGS polish (0 = off)
	int lbfgsHistory = 10;               // Curvature pairs (s, y) kept in memory
	double lbfgsTol = 1e-8;              // Gradient L2 norm stop tolerance
	bool includeHessian = true;
	bool includeLaplacian = true;

	std::vector<BoundarySpec> boundarySpecs;
	std::vector<BoundarySpec> dataSpecs;

	std::vector<SubnetworkSpec> subnetworks;
	int subnetworkHiddenLayers = 2;
	int subnetworkNeuronsPerLayer = 32;
	int subnetworkActivationMode = 2;

	bool lbfgsFreezeConstants = false;
	bool lbfgsFreshUniform = true;
	bool adaptiveDataWeight = true;
	bool rebalanceEquations = false;
	int rarInterval = 10;
	int rebalanceInterval = 10;
	int rarCandidateMultiplier = 8;
	int rarMinCandidates = 4096;
	int64_t seed = -1;            // < 0 = random_device, >= 0 = deterministic
	int evalGridPoints = 0;       // 0 = auto (27000 for 3D, 4000 otherwise)
};

class Literal : public Expression
{
public:
	LanguageValue value;
	LanguageValue evaluate() override
	{
		return value;
	}
};

class Variable : public Expression
{
public:
	std::string name;
	int env = 0;
	int lineNum = 0;
	LanguageValue evaluate() override
	{
		
		if (environment.find(name) != environment.end()) return environment[name];
		else
		{
			ThrowError("Variable " + name + " doesn't exist in the current environment", 2, lineNum);
			return 0;
		}
		
	}
};

class Derivative : public Expression
{
public:
	std::string function;
	std::vector<std::string> differentials;
	int lineNum = 0;
	int order = 1;
	LanguageValue evaluate() override
	{
		auto functionIt = environment.find(function);

		if (functionIt == environment.end())
		{
			throw std::runtime_error("Unknown function in derivative: " + function);
		}

		if (!std::holds_alternative<Value>(functionIt->second))
		{
			throw std::runtime_error("Derivative target is not a scalar function: " + function);
		}
		Value currentVal = std::get<Value>(functionIt->second);

		Value inputTensor = std::get<Value>(environment["__input_tensor"]);

		int numRows = tape[currentVal.index.getIndex()].data.getRows();

		if (numRows != 1)
		{
			throw std::runtime_error(
				"Derivative expects a scalar function (1 output row), but function '" + function + "' has " + std::to_string(numRows) + " rows."
			);
		}

		int stopIdx = inputTensor.index.getIndex() - 1;
		for (const std::string& diffVar : differentials)
		{
			auto axisIt = environment.find("__axis_" + diffVar);
			if (axisIt == environment.end())
			{
				throw std::runtime_error("Unknown differential variable: " + diffVar);
			}
			int axisIdx = std::get<int>(axisIt->second);
			backwardfull(currentVal.index.getIndex(), stopIdx, true);
			int gradNodeIdx = tape[inputTensor.index.getIndex()].gradient.index.getIndex();
			Value gradMatrixNode(gradNodeIdx);
			currentVal = extractPartial(gradMatrixNode, axisIdx);
		}

		return currentVal;
	}
};

inline double GetNumericValue(const LanguageValue& val)
{
	if (std::holds_alternative<double>(val)) return std::get<double>(val);
	if (std::holds_alternative<int>(val)) return static_cast<double>(std::get<int>(val));
	return 0.0;
}

class FunctionCall : public Expression
{
public:
    std::string funcName;
    std::vector<std::unique_ptr<Expression>> arguments;
    int lineNum = 0;

    LanguageValue evaluate() override
    {
        auto subIt = subnetworkEvaluators.find(funcName);
        if (subIt != subnetworkEvaluators.end())
        {
            std::vector<Value> valArgs;
            valArgs.reserve(arguments.size());
            int maxCols = 1;

            for (const auto& arg : arguments)
            {
                LanguageValue argVal = arg->evaluate();
                Value v;
                if (std::holds_alternative<Value>(argVal))
                    v = std::get<Value>(argVal);
                else if (std::holds_alternative<double>(argVal) || std::holds_alternative<int>(argVal))
                    v = CreateConstant(GetNumericValue(argVal));
                else
                    ThrowError("Invalid argument type for subnetwork " + funcName, 2, lineNum);

                const Matrix& m = tape[v.index.getIndex()].data;
                if (m.getRows() != 1)
                    ThrowError("Subnetwork argument must be scalar (1 row): " + funcName, 2, lineNum);
                maxCols = std::max(maxCols, m.getColumns());
                valArgs.push_back(v);
            }

            // Broadcast any 1x1 constant args to match batched [1 x N] tensors
            for (auto& v : valArgs)
            {
                if (tape[v.index.getIndex()].data.getColumns() == 1 && maxCols > 1)
                    v = v + CreateZeroMatrixLike(Matrix(1, maxCols));
            }
            return subIt->second(valArgs);
        }

        if (arguments.size() != 1)
            ThrowError("Function '" + funcName + "' expects exactly 1 argument.", 2, lineNum);

        LanguageValue argVal = arguments[0]->evaluate();

		if (std::holds_alternative<Value>(argVal))
		{
			Value v = std::get<Value>(argVal);
			if (funcName == "sin") return v.sin();
			if (funcName == "cos") return v.cos();
			if (funcName == "ln") return v.ln();
			if (funcName == "exp") return v.exp();
			if (funcName == "sqrt") return v.sqrt();
			if (funcName == "tan") return v.tan();
			if (funcName == "tanh") return v.tanh();
			if (funcName == "abs") return v.abs();
			if (funcName == "divergence" || funcName == "div")
			{
				Value input = std::get<Value>(environment["__input_tensor"]);
				if (auto* variable = dynamic_cast<Variable*>(arguments[0].get()))
				{
					auto axesIt = vectorFieldAxes.find(variable->name);
					if (axesIt == vectorFieldAxes.end())
					{
						throw std::runtime_error("No axis mapping found for vector field: " + variable->name);
					}	
					return divergence(v, input, axesIt->second);
				}
				int rows = tape[v.index.getIndex()].data.getRows();
				int numInputs = tape[input.index.getIndex()].data.getRows();
				if (rows != numInputs)
					throw std::runtime_error("Divergence of an unnamed vector expression requires row count to match input dimension.");
				std::vector<int> defaultAxes(rows);
				for (int d= 0; d < rows; ++d) defaultAxes[d] = d;
				return divergence(v, input, defaultAxes);
				
			}
			if (funcName == "laplacian" || funcName == "lap")
			{
				Value input = std::get<Value>(environment["__input_tensor"]);
				return laplacian(v, input);
			}
			if (funcName == "gradient" || funcName == "grad" || funcName == "nabla")
			{
			    Value input = std::get<Value>(environment["__input_tensor"]);
			    return gradient(v, input);
			}
			if (funcName == "curl")
			{
			    Value input = std::get<Value>(environment["__input_tensor"]);
			    auto* variable = dynamic_cast<Variable*>(arguments[0].get());
			    if (variable)
			    {
			        auto axesIt = vectorFieldAxes.find(variable->name);
			        if (axesIt == vectorFieldAxes.end())
			        {
			            throw std::runtime_error("No axis mapping found for vector field: " + variable->name);
			        }
			        return curl(v, input, axesIt->second);
			    }
			    int rows = tape[v.index.getIndex()].data.getRows();
			    int inputRows = tape[input.index.getIndex()].data.getRows();
			    if (rows == 2 && inputRows >= 2)
			    {
			        return curl(v, input, {0, 1});
			    }
			    if (rows == 3 && inputRows >= 3)
			    {
			        return curl(v, input, {0, 1, 2});
			    }
			    throw std::runtime_error("Curl expects a 2D or 3D vector field.");
			}

			ThrowError("Unknown function: " + funcName, 2, lineNum);
		}
		else if (std::holds_alternative<double>(argVal) || std::holds_alternative<int>(argVal))
		{
			double d = GetNumericValue(argVal);
			if (funcName == "sin") return std::sin(d);
			if (funcName == "cos") return std::cos(d);
			if (funcName == "ln") return std::log(d);
			if (funcName == "exp") return std::exp(d);
			if (funcName == "sqrt") return std::sqrt(d);
			if (funcName == "tan") return std::tan(d);
			if (funcName == "tanh") return std::tanh(d);
			if (funcName == "abs") return std::abs(d);

			ThrowError("Unknown function: " + funcName, 2, lineNum);
		}

		ThrowError("Invalid argument type for function call " + funcName, 2, lineNum);
		return 0;
	}
};

class Assignment : public Expression
{
public:
	std::unique_ptr<Variable> var;
	std::unique_ptr<Expression> exp;
	int env = 0;
	int lineNum = 0;
	LanguageValue evaluate() override
	{
		environment[var->name] = exp->evaluate();
		return environment[var->name];
	}
};

class Unary : public Expression
{
public:
	std::unique_ptr<Expression> exp;
	TokenType operation = NULLTYPE;
	int lineNum = 0;

	LanguageValue evaluate() override
	{
		LanguageValue expVal = exp->evaluate();

		if (operation == TokenType::MINUS)
		{
			if (std::holds_alternative<int>(expVal)) return (-std::get<int>(expVal));
			else if(std::holds_alternative<double>(expVal)) return (-std::get<double>(expVal));
			else if(std::holds_alternative<Value>(expVal)) return (std::get<Value>(expVal) * -1.0);
			else
			{
				ThrowError("Can't Perform Unary Operation '-' on this Type", 2, lineNum);
			}
		}
		return 0;
	}
};

class Binary : public Expression
{
public:
	std::unique_ptr<Expression> left;
	std::unique_ptr<Expression> right;
	TokenType operation = NULLTYPE;
	int lineNum = 0;

	LanguageValue evaluate() override
	{
		LanguageValue leftVal = left->evaluate();
		LanguageValue rightVal = right->evaluate();
		
		bool isComparison = operation == TokenType::LESS || operation == TokenType::GREATER || operation == TokenType::GREATEREQUAL || operation == TokenType::LESSEQUAL;

		if (isComparison)
		{
			auto compareScalars = [&](double a, double b) -> bool
			{
				switch (operation)
				{
					case TokenType::LESS: return a < b;
					case TokenType::GREATER: return a > b;
					case TokenType::LESSEQUAL: return a <= b;
					case TokenType::GREATEREQUAL: return a >= b;
					default: return false;
				}
			};
			auto compareValues = [&](const Value& a, const Value& b) -> Value
			{
				switch (operation)
				{
					case TokenType::LESS: return a < b;
					case TokenType::GREATER: return a > b;
					case TokenType::LESSEQUAL: return a <= b;
					case TokenType::GREATEREQUAL: return a >= b;
					default: return CreateConstant(0.0);
				}
			};
			auto isNumeric = [](const LanguageValue& value)
			{
				return std::holds_alternative<int>(value) || std::holds_alternative<double>(value);
			};

			auto toDouble = [](const LanguageValue& value) -> double
			{
				if (std::holds_alternative<int>(value))
					return static_cast<double>(std::get<int>(value));
				return std::get<double>(value);
			};

			bool leftIsValue = std::holds_alternative<Value>(leftVal);
			bool rightIsValue = std::holds_alternative<Value>(rightVal);

			if (leftIsValue && rightIsValue)
			{
				return compareValues(std::get<Value>(leftVal), std::get<Value>(rightVal));
			}
			if (leftIsValue && isNumeric(rightVal))
			{
				Value rightConstant = CreateConstant(toDouble(rightVal));
				return compareValues(std::get<Value>(leftVal), rightConstant);
			}
			if (isNumeric(leftVal) && rightIsValue)
			{
				Value leftConstant = CreateConstant(toDouble(leftVal));
				return compareValues(leftConstant, std::get<Value>(rightVal));
			}
			if (isNumeric(leftVal) && isNumeric(rightVal))
			{
				return compareScalars(toDouble(leftVal), toDouble(rightVal));
			}

			ThrowError("Comparison requires numeric operands", 2, lineNum);
			return 0;
		}
		
		if (std::holds_alternative<int>(leftVal) && std::holds_alternative<int>(rightVal))
		{
			if (operation == TokenType::PLUS) return (std::get<int>(leftVal) + std::get<int>(rightVal));
			else if (operation == TokenType::MINUS) return (std::get<int>(leftVal) - std::get<int>(rightVal));
			else if (operation == TokenType::MULTIPLY) return (std::get<int>(leftVal) * std::get<int>(rightVal));
			else if (operation == TokenType::DIVIDE) return static_cast<double>((static_cast<double>(std::get<int>(leftVal)) / std::get<int>(rightVal)));
			else if (operation == TokenType::POWER) return std::pow(std::get<int>(leftVal), std::get<int>(rightVal));
			else return 0;
		}
		else if (std::holds_alternative<int>(leftVal) && std::holds_alternative<double>(rightVal))
		{
			if (operation == TokenType::PLUS) return (double)(std::get<int>(leftVal) + std::get<double>(rightVal));
			else if (operation == TokenType::MINUS) return (double)(std::get<int>(leftVal) - std::get<double>(rightVal));
			else if (operation == TokenType::MULTIPLY) return (double)(std::get<int>(leftVal) * std::get<double>(rightVal));
			else if (operation == TokenType::DIVIDE) return (double)(std::get<int>(leftVal) / std::get<double>(rightVal));
			else if (operation == TokenType::POWER) return std::pow(std::get<int>(leftVal), std::get<double>(rightVal));
			else return 0.0;
		}
		else if (std::holds_alternative<double>(leftVal) && std::holds_alternative<int>(rightVal))
		{
			if (operation == TokenType::PLUS) return (double)(std::get<double>(leftVal) + std::get<int>(rightVal));
			else if (operation == TokenType::MINUS) return (double)(std::get<double>(leftVal) - std::get<int>(rightVal));
			else if (operation == TokenType::MULTIPLY) return (double)(std::get<double>(leftVal) * std::get<int>(rightVal));
			else if (operation == TokenType::DIVIDE) return (double)(std::get<double>(leftVal) / std::get<int>(rightVal));
			else if (operation == TokenType::POWER) return std::pow(std::get<double>(leftVal), std::get<int>(rightVal));
			else return 0.0;
		}
		else if (std::holds_alternative<double>(leftVal) && std::holds_alternative<double>(rightVal))
		{
			if (operation == TokenType::PLUS) return (double)(std::get<double>(leftVal) + std::get<double>(rightVal));
			else if (operation == TokenType::MINUS) return (double)(std::get<double>(leftVal) - std::get<double>(rightVal));
			else if (operation == TokenType::MULTIPLY) return (double)(std::get<double>(leftVal) * std::get<double>(rightVal));
			else if (operation == TokenType::DIVIDE) return (double)(std::get<double>(leftVal) / std::get<double>(rightVal));
			else if (operation == TokenType::POWER) return std::pow(std::get<double>(leftVal), std::get<double>(rightVal));
			else return 0.0;
		}
		else if (std::holds_alternative<Value>(leftVal) && std::holds_alternative<Value>(rightVal))
		{
			if (operation == TokenType::PLUS) return (Value)(std::get<Value>(leftVal) + std::get<Value>(rightVal));
			else if (operation == TokenType::MINUS) return (Value)(std::get<Value>(leftVal) - std::get<Value>(rightVal));
			else if (operation == TokenType::MULTIPLY) return (Value)(std::get<Value>(leftVal) * std::get<Value>(rightVal));
			else if (operation == TokenType::DIVIDE) return (Value)(std::get<Value>(leftVal) / std::get<Value>(rightVal));
			else if (operation == TokenType::POWER) return std::get<Value>(leftVal).pow(std::get<Value>(rightVal));
			else return 0.0;
		}
		else if (std::holds_alternative<Value>(leftVal) && std::holds_alternative<double>(rightVal))
		{
			if (operation == TokenType::PLUS) return (Value)(std::get<Value>(leftVal) + CreateConstant(std::get<double>(rightVal)));
			else if (operation == TokenType::MINUS) return (Value)(std::get<Value>(leftVal) - CreateConstant(std::get<double>(rightVal)));
			else if (operation == TokenType::MULTIPLY) return (Value)(std::get<Value>(leftVal) * CreateConstant(std::get<double>(rightVal)));
			else if (operation == TokenType::DIVIDE) return (Value)(std::get<Value>(leftVal) / CreateConstant(std::get<double>(rightVal)));
			else if (operation == TokenType::POWER) return std::get<Value>(leftVal).pow(std::get<double>(rightVal));
			else return 0.0;
		}
		else if (std::holds_alternative<Value>(leftVal) && std::holds_alternative<int>(rightVal))
		{
			if (operation == TokenType::PLUS) return (Value)(std::get<Value>(leftVal) + CreateConstant(std::get<int>(rightVal)));
			else if (operation == TokenType::MINUS) return (Value)(std::get<Value>(leftVal) - CreateConstant(std::get<int>(rightVal)));
			else if (operation == TokenType::MULTIPLY) return (Value)(std::get<Value>(leftVal) * CreateConstant(std::get<int>(rightVal)));
			else if (operation == TokenType::DIVIDE) return (Value)(std::get<Value>(leftVal) / CreateConstant(std::get<int>(rightVal)));
			else if (operation == TokenType::POWER) return std::get<Value>(leftVal).pow(static_cast<double>(std::get<int>(rightVal)));
			else return 0.0;
		}
		else if (std::holds_alternative<double>(leftVal) && std::holds_alternative<Value>(rightVal))
		{
			if (operation == TokenType::PLUS) return (Value)(CreateConstant(std::get<double>(leftVal)) + std::get<Value>(rightVal));
			else if (operation == TokenType::MINUS) return (Value)(CreateConstant(std::get<double>(leftVal)) - std::get<Value>(rightVal));
			else if (operation == TokenType::MULTIPLY) return (Value)(CreateConstant(std::get<double>(leftVal)) * std::get<Value>(rightVal));
			else if (operation == TokenType::DIVIDE) return (Value)(CreateConstant(std::get<double>(leftVal)) / std::get<Value>(rightVal));
			else if (operation == TokenType::POWER) return CreateConstant(std::get<double>(leftVal)).pow(std::get<Value>(rightVal));
			else return 0.0;
		}
		else if (std::holds_alternative<int>(leftVal) && std::holds_alternative<Value>(rightVal))
		{
			if (operation == TokenType::PLUS) return (Value)(CreateConstant(std::get<int>(leftVal)) + std::get<Value>(rightVal));
			else if (operation == TokenType::MINUS) return (Value)(CreateConstant(std::get<int>(leftVal)) - std::get<Value>(rightVal));
			else if (operation == TokenType::MULTIPLY) return (Value)(CreateConstant(std::get<int>(leftVal)) * std::get<Value>(rightVal));
			else if (operation == TokenType::DIVIDE) return (Value)(CreateConstant(std::get<int>(leftVal)) / std::get<Value>(rightVal));
			else if (operation == TokenType::POWER) return CreateConstant(static_cast<double>(std::get<int>(leftVal))).pow(std::get<Value>(rightVal));
			else return 0.0;
		}
		else
		{
			ThrowError("No Operations Match the Data Types", 2, lineNum);
			return 0;
		}
		
	}
};


class Statement : public ASTNode
{

};

class ExpressionStatement : public Statement
{
public:
	std::unique_ptr<Expression> expression;
	LanguageValue evaluate() override
	{
		return expression->evaluate();
	}
};



enum ParseMode
{
	PRIMARY,
	POWERMODE,
	UNARY,
	MULTIPLICATION,
	ADDITION,
	COMPARISON,
	ASSIGNMENT
};

std::vector<std::string> ParseDerivativeDenominator(const std::string& denToken, int expectedOrder, const std::vector<std::string>& knownInputs, int lineNum)
{
	std::vector<std::string> sortedInputs = knownInputs;
	std::sort(sortedInputs.begin(), sortedInputs.end(), [](const std::string& a, const std::string& b) { return a.size() > b.size(); });
	std::function<bool(size_t, std::vector<std::string>&)> parseChunk =
		[&](size_t pos, std::vector<std::string>& out) -> bool
	{
		if (pos == denToken.size()) return true;

		if (pos > 0)
		{
			if (denToken[pos] != 'd') return false;
			pos++;
			if (pos >= denToken.size()) return false;
		}

		std::vector<std::string> candidates;
		if (!sortedInputs.empty())
		{
			for (const auto& name : sortedInputs)
			{
				if (denToken.compare(pos, name.size(), name) == 0)
				{
					candidates.push_back(name);
				}
			}
		}
		else
		{
			size_t end = pos;
			while (end < denToken.size() &&
			       (end == pos || denToken[end] != 'd') &&
			       !std::isdigit(static_cast<unsigned char>(denToken[end])))
			{
				end++;
			}
			if (end > pos) candidates.push_back(denToken.substr(pos, end - pos));
		}

		for (const auto& var : candidates)
		{
			size_t nextPos = pos + var.size();
			int varOrder = 1;
			if (nextPos < denToken.size() && std::isdigit(static_cast<unsigned char>(denToken[nextPos])))
			{
				size_t numStart = nextPos;
				while (nextPos < denToken.size() && std::isdigit(static_cast<unsigned char>(denToken[nextPos])))
				{
					nextPos++;
				}
				varOrder = std::stoi(denToken.substr(numStart, nextPos - numStart));
				if (varOrder <= 0) continue;
			}

			out.insert(out.end(), varOrder, var);
			if (parseChunk(nextPos, out)) return true;
			out.resize(out.size() - varOrder);
		}
		return false;
	};

	std::vector<std::string> differentials;
	if (!parseChunk(0, differentials) || static_cast<int>(differentials.size()) != expectedOrder)
	{
		ThrowError("Derivative order mismatch", 1, lineNum);
	}
	return differentials;
}

std::unique_ptr<Expression> ParseExpression(const std::vector<Token>& tokens, ParseMode mode, int& index, int env, const std::vector<std::string>& knownInputs = {})
{
	if (mode == PRIMARY)
	{
		if (index < tokens.size() && tokens[index].type == NUMBER)
		{
			auto literal = std::make_unique<Literal>();
			if (tokens[index].value.find_first_of(".eE") != std::string::npos) literal->value = std::stod(tokens[index].value);
			else literal->value = std::stod(tokens[index].value);
		
			index++;
		
			return literal;
		}
		else if (index < tokens.size() && tokens[index].type == VARIABLE)
		{
			std::string name = tokens[index].value;
			int linenum = tokens[index].lineNumber;
			
			if (index + 1 < tokens.size() && tokens[index + 1].type == LEFT_PAREN)
			{
				index+=2;
				auto funcCall = std::make_unique<FunctionCall>();
				funcCall->funcName = name;
				funcCall->lineNum = linenum;
				
				while (index < tokens.size() && tokens[index].type != RIGHT_PAREN)
    			{
    			    auto arg = ParseExpression(tokens, COMPARISON, index, env, knownInputs);
    			    if (!arg)
    			    {
    			        ThrowError("Invalid argument in call to '" + name + "'", 1, linenum);
    			        return nullptr;
    			    }
    			    funcCall->arguments.push_back(std::move(arg));
    			    if (index < tokens.size() && tokens[index].type == COMMA)
    			        index++;
    			    else
    			        break;
    			}

				if (index >= tokens.size() || tokens[index].type != RIGHT_PAREN)
				{
					ThrowError("Expected ')' after function argument", 1, linenum);
					return nullptr;
				}
				index++;
				return funcCall;
			}
			auto variable = std::make_unique<Variable>();
			variable->name = name;
			variable->env = env;
			variable->lineNum = linenum;

			index++;
			if (index < tokens.size() && tokens[index].type == LEFT_BRACKET)
			{
				ThrowError("Array indexing is not supported for '" + name + "'", 1, linenum);
				return nullptr;
			}
			return variable;
			
		}
		else if (index < tokens.size() && tokens[index].type == DERIVATIVE)
		{
			int linenum = tokens[index].lineNumber;
			auto derivative = std::make_unique<Derivative>();

			index++;
			int derivativeOrder = 1;
			if (index >= tokens.size())
			{
				ThrowError("Expected a token but went out of bounds", 1, linenum);
			}
			if (tokens[index].type == NUMBER)
			{
				derivativeOrder = std::stoi(tokens[index].value);
				index++;
			}
			if (index >= tokens.size())
			{
				ThrowError("Expected a token but went out of bounds", 1, linenum);
			}
			if (tokens[index].type == VARIABLE)
			{
				std::string func = tokens[index].value;
				derivative->function = func;
				derivative->lineNum = linenum;
				derivative->order = derivativeOrder;
				index++;
				if (index >= tokens.size())
				{
					ThrowError("Expected a token but went out of bounds", 1, linenum);
				}
				if (tokens[index].type != DIVIDE)
				{
					ThrowError("Expected '/' after variable in derivative", 1, linenum);
				}
				index++;
				if (index >= tokens.size())
				{
					ThrowError("Expected a token but went out of bounds", 1, linenum);
				}
				if (tokens[index].type != DERIVATIVE)
				{
					ThrowError("Expected 'd' after '/' in derivative", 1, linenum);
				}
				index++;
				if (index >= tokens.size())
				{
					ThrowError("Expected a token but went out of bounds", 1, linenum);
				}
				if (tokens[index].type != VARIABLE)
				{
					ThrowError("Expected variable after 'd' in derivative", 1, linenum);
				}
				
				std::string actualDifferential = tokens[index].value;
				
				derivative->differentials = ParseDerivativeDenominator(tokens[index].value, derivativeOrder, knownInputs, linenum);
				index++;
			}
			else
			{
				ThrowError("Expected variable after 'd' in derivative", 1, linenum);
			}
			return derivative;
		}
		else if (index < tokens.size() && tokens[index].type == LEFT_PAREN)
		{
			int linenum = tokens[index].lineNumber;
			index++;
			std::unique_ptr<Expression> exp = ParseExpression(tokens, COMPARISON, index, env, knownInputs);
		
			if (index >= tokens.size() || tokens[index].type != RIGHT_PAREN)
			{
				ThrowError("Expected ')'", 1, linenum);
				return nullptr;
			}
			index++;
			return exp;
		}
		else if (index < tokens.size() && tokens[index].type == LEFT_BRACKET)
		{
			int linenum = tokens[index].lineNumber;
			ThrowError("Unexpected '[' in expression; brackets are only valid for [min, max] bounds", 1, linenum);
			return nullptr;
		}
		else
		{
			return nullptr;
		}
	}
	if (mode == POWERMODE)
	{
		std::unique_ptr<Expression> left = ParseExpression(tokens, PRIMARY, index, env, knownInputs);
		if (!left) return nullptr;

		if (index < tokens.size() && tokens[index].type == TokenType::POWER)
		{
			int lineNum = tokens[index].lineNumber;
			index++;

			std::unique_ptr<Expression> right = ParseExpression(tokens, UNARY, index, env, knownInputs);
			if (!right)
			{
				ThrowError("Invalid exponentiation expression", 1, lineNum);
				return nullptr;
			}

			auto op = std::make_unique<Binary>();
			op->left = std::move(left);
			op->operation = TokenType::POWER;
			op->right = std::move(right);
			op->lineNum = lineNum;
			return op;
		}

		return left;
	}
	if (mode == UNARY)
	{
		if (index < tokens.size() && (tokens[index].type == MINUS || tokens[index].type == PLUS))
		{
			int lineNum = tokens[index].lineNumber;
			TokenType opType = tokens[index].type;
			index++;

			std::unique_ptr<Expression> exp = ParseExpression(tokens, POWERMODE, index, env, knownInputs);
			if (!exp)
			{
				ThrowError("Invalid unary expression", 1, lineNum);
				return nullptr;
			}
			if (opType == PLUS) return exp;

			auto unary = std::make_unique<Unary>();
			unary->exp = std::move(exp);
			unary->operation = MINUS;
			unary->lineNum = lineNum;
			return unary;
		}

		return ParseExpression(tokens, POWERMODE, index, env, knownInputs);
	}
	if (mode == MULTIPLICATION)
	{
		std::unique_ptr<Expression> left = ParseExpression(tokens, UNARY, index, env, knownInputs);

		while (index < tokens.size() && (tokens[index].type == MULTIPLY || tokens[index].type == DIVIDE || ((tokens[index].type == VARIABLE || tokens[index].type == LEFT_PAREN || tokens[index].type == DERIVATIVE) && index > 0 && tokens[index].lineNumber == tokens[index - 1].lineNumber)))
		{
			TokenType operation = MULTIPLY;
			if (tokens[index].type == MULTIPLY || tokens[index].type == DIVIDE)
			{
				operation = tokens[index].type;
				index++;
			}
			

			std::unique_ptr<Expression> right = ParseExpression(tokens, UNARY, index, env, knownInputs);
			auto op = std::make_unique<Binary>();
			op->left = std::move(left);
			op->operation = operation;
			op->right = std::move(right);

			left = std::move(op);
		}

		return left;
	}
	if (mode == ADDITION)
	{
		
		std::unique_ptr<Expression> left = ParseExpression(tokens, MULTIPLICATION, index, env, knownInputs);
		
		while (index < tokens.size() && (tokens[index].type == PLUS || tokens[index].type == MINUS))
		{
			int lineNum = tokens[index].lineNumber;
			TokenType operation = tokens[index].type;
			index++;

			std::unique_ptr<Expression> right = ParseExpression(tokens, MULTIPLICATION, index, env, knownInputs);
			auto op = std::make_unique<Binary>();
			op->left = std::move(left);
			op->operation = operation;
			op->right = std::move(right);
			op->lineNum = lineNum;
			left = std::move(op);
		}

		return left;


	}
	if (mode == COMPARISON)
	{
		std::unique_ptr<Expression> left = ParseExpression(tokens, ADDITION, index, env, knownInputs);

		while (index < tokens.size() && (tokens[index].type == LESS || tokens[index].type == GREATER || tokens[index].type == GREATEREQUAL || tokens[index].type == LESSEQUAL))
		{
			int lineNum = tokens[index].lineNumber;
			TokenType operation = tokens[index].type;
			index++;

			std::unique_ptr<Expression> right = ParseExpression(tokens, ADDITION, index, env, knownInputs);
			if (!left || !right)
			{
				ThrowError("Invalid comparison expression", 1, lineNum);
				return nullptr;
			}

			auto op = std::make_unique<Binary>();
			op->left = std::move(left);
			op->operation = operation;
			op->right = std::move(right);
			op->lineNum = lineNum;

			left = std::move(op);
		}
		return left;
	}
	if (mode == ASSIGNMENT)
	{
		std::unique_ptr<Expression> left = ParseExpression(tokens, COMPARISON, index, env, knownInputs);
		while (index < tokens.size() && (tokens[index].type == EQUALS))
		{
			int linenum = tokens[index].lineNumber;
			index++;

			Variable* variable = dynamic_cast<Variable*>(left.get());//check if left is actually a variable, if not throw an error

			if (variable == nullptr)
			{
				ThrowError("Left side of assignment must be a variable", 1, linenum);
				return nullptr;
			}

			
			auto assign = std::make_unique<Assignment>();

			assign->var = std::unique_ptr<Variable>(static_cast<Variable*>(left.release()));//since we already know left is a Variable we can do this safely
			assign->env = env;
			assign->lineNum = linenum;

			std::unique_ptr<Expression> right = ParseExpression(tokens, COMPARISON, index, env, knownInputs);
			assign->exp = std::move(right);
			
			left = std::move(assign);
		}

		return left;
	}
	return nullptr;
}

std::unique_ptr<Statement> ParseStatement(const std::vector<Token>& tokens, int& index, int env)
{
	if (index >= tokens.size()) return nullptr;
	int linenum = tokens[index].lineNumber;

	auto expression = ParseExpression(tokens, ASSIGNMENT, index, env);
	if (!expression)
	{
		return nullptr;
	}
	auto statement = std::make_unique<ExpressionStatement>();
	statement->expression = std::move(expression);

	return statement;
}

void Parse(std::vector<Token> tokens)
{
	
	int index = 0;
	while (index < tokens.size())
	{
		std::unique_ptr<Statement> statement = ParseStatement(tokens, index, 0);

		if (!statement)
		{
			ThrowError("Parser Returned NULL", 2, tokens[index].lineNumber);
			return;
		}

		statement->evaluate();
		
	}
	
	/*for (const auto& pair : environment)
	{
		if (std::holds_alternative<double>(pair.second)) std::cout << pair.first << ": " << std::get<double>(pair.second) << "\n";
		else if (std::holds_alternative<int>(pair.second)) std::cout << pair.first << ": " << std::get<int>(pair.second) << "\n";
		else if (std::holds_alternative<std::string>(pair.second)) std::cout << pair.first << ": " << std::get<std::string>(pair.second) << "\n";
		else if (std::holds_alternative<bool>(pair.second)) std::cout << pair.first << ": " << std::get<bool>(pair.second) << "\n";
		
	}*/
}

bool IsNameAlreadyDefined(const std::string& name, const ProblemConfig& config)
{
	if (std::find(config.inputNames.begin(), config.inputNames.end(), name) != config.inputNames.end())
	{
		return true;
	}
	if (std::find(config.outputNames.begin(), config.outputNames.end(), name) != config.outputNames.end())
	{
		return true;
	}

	for (const auto& field : config.vectorFields)
	{
		if (field.name == name)
			return true;
	}
	for (const auto& sub : config.subnetworks)
    	if (sub.name == name) return true;

	
	if (config.trainableConstants.count(name))
		return true;
	if (environment.count(name))
		return true;

	return false;
}

void ParseConstantSection(const std::vector<Token>& tokens, int& index, ProblemConfig& config)
{
	int initialIndex = index;
	if (index < tokens.size() && tokens[index].type == VARIABLE)
	{
		std::string varName = tokens[index].value;
		index++;
		if (index < tokens.size() && tokens[index].type == EQUALS)
		{
			index++;
			if (index < tokens.size() && tokens[index].type == UNKNOWN)
			{
				int lineNum = tokens[index].lineNumber;
				config.trainableConstants[varName] = 1.0;
				index++;
				if (index < tokens.size() && tokens[index].type == LEFT_PAREN)
				{
					index++;
					auto guessExp = ParseExpression(tokens, ADDITION, index, 0);
					if (!guessExp)
					{
						ThrowError("Expected numeric initial guess inside '?('", 1, lineNum);
						return;
					}
					config.trainableConstants[varName] = GetNumericValue(guessExp->evaluate());
					if (index >= tokens.size() || tokens[index].type != RIGHT_PAREN)
					{
						ThrowError("Expected ')' after initial guess", 1, lineNum);
						return;
					}
					index++;
				}
				return;
			}
		}
	}

	index = initialIndex;
	int startIdx = index;
	auto statement = ParseStatement(tokens, index, 0);
	if (statement)
	{
		statement->evaluate();
	}
	if (index == startIdx) index++;
}
void ParseInputSection(const std::vector<Token>& tokens, int& index, ProblemConfig& config)
{
	if (index >= tokens.size() || tokens[index].type != VARIABLE)
	{
		index++;
		return;
	}
	int linenum = tokens[index].lineNumber;

	std::string varName = tokens[index].value;
	if (IsNameAlreadyDefined(varName, config))
	{
		ThrowError("Input name '" + varName + "' is already defined.", 1, tokens[index].lineNumber);
		return;
	}
	index++;
	if (index >= tokens.size())
	{
		ThrowError("Expected a token but went out of bounds", 1, linenum);
	}
	if (tokens[index].type != COLON) ThrowError("Expected ':' after input declaration", 1, tokens[index].lineNumber);
	index++;
	if (index >= tokens.size())
	{
		ThrowError("Expected a token but went out of bounds", 1, linenum);
	}
	if (tokens[index].type != LEFT_BRACKET) ThrowError("Expected '[' after ':'", 1, tokens[index].lineNumber);
	index++;
	if (index >= tokens.size())
	{
		ThrowError("Expected a token but went out of bounds", 1, linenum);
	}
	auto minExp = ParseExpression(tokens, ADDITION, index, 0);
	if (!minExp)
	{
		ThrowError("Expected a minimum value but didn't find one", 1, linenum);
	}
	double minVal = GetNumericValue(minExp->evaluate());

	if (tokens[index].type != COMMA) ThrowError("Expected ',' after min bound", 1, tokens[index].lineNumber);
	index++;
	if (index >= tokens.size())
	{
		ThrowError("Expected a token but went out of bounds", 1, linenum);
	}
	auto maxExp = ParseExpression(tokens, ADDITION, index, 0);
	if (!maxExp)
	{
		ThrowError("Expected a maximum value but didn't find one", 1, linenum);
	}
	double maxVal = GetNumericValue(maxExp->evaluate());
	if (tokens[index].type != RIGHT_BRACKET) ThrowError("Expected ']' after max bound", 1, tokens[index].lineNumber);
	index++;
	config.inputNames.push_back(varName);
	config.inputBounds[varName] = {minVal, maxVal};
}

void ParseOutputSection(const std::vector<Token>& tokens, int& index, ProblemConfig& config)
{
	if (index >= tokens.size() || tokens[index].type != VARIABLE)
	{
		index++;
		return;
	}
	int linenum = tokens[index].lineNumber;

	std::string outName = tokens[index].value;
	if (IsNameAlreadyDefined(outName, config))
	{
		ThrowError("Output name '" + outName + "' is already defined.", 1, tokens[index].lineNumber);
		return;
	}
	index++;
	if (index < tokens.size() && tokens[index].type == LEFT_PAREN)
	{
		index++;
		if (index >= tokens.size())
		{
			ThrowError("Expected a token but went out of bounds", 1, linenum);
		}
		while (index < tokens.size() && tokens[index].type != RIGHT_PAREN)
		{
			if (tokens[index].type == VARIABLE)
			{
				config.outputDependencies[outName].push_back(tokens[index].value);
				index++;
			}
			else if (tokens[index].type == COMMA)
			{
				index++;
			}
			else
			{
				index++;
			}
		}
		
		if (index >= tokens.size())
		{
			ThrowError("Expected a token but went out of bounds", 1, linenum);
		}
		if (index < tokens.size() && tokens[index].type == RIGHT_PAREN) index++;
		
		
		
	}
	config.outputNames.push_back(outName);
}

void ParseVectorFieldSection(const std::vector<Token>& tokens, int& index, ProblemConfig& config)
{
	if (index >= tokens.size() || tokens[index].type != VARIABLE)
	{
		ThrowError("Expected a vector field name", 1, index < tokens.size() ? tokens[index].lineNumber : 0);
		return;
	}

	VectorField field;

	field.name = tokens[index].value;
	if (IsNameAlreadyDefined(field.name, config))
	{
		ThrowError("Vector field name '" + field.name + "' is already defined.", 1, tokens[index].lineNumber);
		return;
	}
	index++;
	if (index >= tokens.size() || tokens[index].type != LEFT_PAREN)
	{
		ThrowError("Expected '(' after vector field name", 1, tokens[index - 1].lineNumber);
		return;
	}
	index++;
	while (index < tokens.size() && tokens[index].type != RIGHT_PAREN)
	{
		if (tokens[index].type == VARIABLE)
		{
			std::string component = tokens[index].value;

			auto it = std::find(config.outputNames.begin(), config.outputNames.end(), component);
			if (it == config.outputNames.end())
			{
				ThrowError("Expected a vector field component: " + component, 1, tokens[index].lineNumber);
				return;
			}
			if (std::find(field.components.begin(), field.components.end(), component) != field.components.end())
			{
				ThrowError("Duplicate component: " + component, 1, tokens[index].lineNumber);
				return;
			}
			field.components.push_back(component);
			index++;
		}
		else if (tokens[index].type == COMMA)
		{
			index++;
		}
		else
		{
			ThrowError("Expected a component name or ',' in vector field", 1, tokens[index].lineNumber);
			return;
		}
	}
	if (index >= tokens.size() || tokens[index].type != RIGHT_PAREN)
	{
		ThrowError("Expected ')' after vector field components", 1, tokens[index - 1].lineNumber);
		return;
	}
	index++;
	if (field.components.empty())
	{
		ThrowError("Vector field must contain at least one component", 1, tokens[index - 1].lineNumber);
		return;
	}

	if (field.components.size() > config.inputNames.size())
	{
		ThrowError("Vector field '" + field.name + "' has more components than there are input dimensions.", 1, tokens[index -1].lineNumber);
		return;
	}
	std::vector<std::string> sharedSpatialInputs;
	bool hasDeps = false;
	for (const auto& comp : field.components)
	{
		auto depIt = config.outputDependencies.find(comp);
		if (depIt != config.outputDependencies.end() && !depIt->second.empty())
		{
			if (!hasDeps)
			{
				sharedSpatialInputs = depIt->second;
				hasDeps = true;
			}
			else
			{
				std::vector<std::string> intersection;
				for (const auto& inp : sharedSpatialInputs)
				{
					if (std::find(depIt->second.begin(), depIt->second.end(), inp) != depIt->second.end())
						intersection.push_back(inp);
				}
				sharedSpatialInputs = std::move(intersection);
			}
		}
	}

	if (hasDeps && sharedSpatialInputs.size() == field.components.size())
	{
		for (const auto& inpName : sharedSpatialInputs)
		{
			auto inIt = std::find(config.inputNames.begin(), config.inputNames.end(), inpName);
			if (inIt == config.inputNames.end())
			{
				ThrowError("Unknown input '" + inpName + "' in vector field dependency.", 1, tokens[index - 1].lineNumber);
				return;
			}
			field.axes.push_back(static_cast<int>(std::distance(config.inputNames.begin(), inIt)));
		}
	}
	else
	{
		for (size_t i = 0; i < field.components.size(); i++)
			field.axes.push_back(static_cast<int>(i));
	}
	config.vectorFields.push_back(field);
}

void ParseEquationSection(const std::vector<Token>& tokens, int& index, ProblemConfig& config)
{
	int lineNum = index < tokens.size() ? tokens[index].lineNumber : 0;
	auto lhs = ParseExpression(tokens, COMPARISON, index, 0, config.inputNames);
	if (!lhs)
	{
		ThrowError("Expected left-hand side expression in differential equation", 1, lineNum);
		return;
	}
	if (index >= tokens.size() || tokens[index].type != EQUALS)
	{
		ThrowError("Expected '=' in differential equation", 1, lineNum);
		return;
	}
	index++;
	auto rhs = ParseExpression(tokens, COMPARISON, index, 0, config.inputNames);
	if (!rhs)
	{
		ThrowError("Expected right-hand side expression after '=' in differential equation", 1, lineNum);
		return;
	}

	auto residual = std::make_unique<Binary>();
	residual->left = std::move(lhs);
	residual->operation = MINUS;
	residual->right = std::move(rhs);
	config.equationAsts.push_back(std::move(residual));
}

void ParseSubnetworkSection(const std::vector<Token>& tokens, int& index, ProblemConfig& config)
{
    if (index >= tokens.size() || tokens[index].type != VARIABLE) { index++; return; }
    int lineNum = tokens[index].lineNumber;

    SubnetworkSpec spec;
    spec.name = tokens[index].value;
    if (IsNameAlreadyDefined(spec.name, config))
        ThrowError("Subnetwork name '" + spec.name + "' is already defined.", 1, lineNum);
    index++;

    if (index >= tokens.size() || tokens[index].type != LEFT_PAREN)
        ThrowError("Expected '(' after subnetwork name", 1, lineNum);
    index++;

    while (index < tokens.size() && tokens[index].type != RIGHT_PAREN)
    {
        if (tokens[index].type == VARIABLE) { spec.argNames.push_back(tokens[index].value); index++; }
        else if (tokens[index].type == COMMA) { index++; }
        else ThrowError("Expected argument name in subnetwork declaration", 1, tokens[index].lineNumber);
    }
    if (index >= tokens.size() || tokens[index].type != RIGHT_PAREN)
        ThrowError("Expected ')' closing subnetwork arguments", 1, lineNum);
    index++;

    if (spec.argNames.empty())
        ThrowError("Subnetwork '" + spec.name + "' must have at least one argument.", 1, lineNum);

    if (index >= tokens.size() || tokens[index].type != COLON)
        ThrowError("Expected ':' after subnetwork signature", 1, lineNum);
    index++;

    for (size_t d = 0; d < spec.argNames.size(); ++d)
    {
        if (d > 0)
        {
            if (index >= tokens.size() || tokens[index].type != COMMA)
                ThrowError("Expected ',' between subnetwork input bounds", 1, lineNum);
            index++;
        }
        if (index >= tokens.size() || tokens[index].type != LEFT_BRACKET)
            ThrowError("Expected '[' for subnetwork input bound", 1, lineNum);
        index++;

        auto minExp = ParseExpression(tokens, ADDITION, index, 0);
        if (!minExp) ThrowError("Expected min bound for subnetwork", 1, lineNum);
        double minVal = GetNumericValue(minExp->evaluate());

        if (index >= tokens.size() || tokens[index].type != COMMA)
            ThrowError("Expected ',' in subnetwork bound", 1, lineNum);
        index++;

        auto maxExp = ParseExpression(tokens, ADDITION, index, 0);
        if (!maxExp) ThrowError("Expected max bound for subnetwork", 1, lineNum);
        double maxVal = GetNumericValue(maxExp->evaluate());

        if (index >= tokens.size() || tokens[index].type != RIGHT_BRACKET)
            ThrowError("Expected ']' closing subnetwork bound", 1, lineNum);
        index++;

        spec.inputBounds.push_back({minVal, maxVal});
    }

    config.subnetworks.push_back(std::move(spec));
}

void ParseNetworkVarSection(const std::vector<Token>& tokens, int& index, ProblemConfig& config)
{
	int startIdx = index;
	auto statement = ParseExpression(tokens, ASSIGNMENT, index, 0);
	if (statement)
	{
		static const std::unordered_set<std::string> knownNetworkVars = {
			"Points_Per_Batch", "Epochs", "omega0", "Activation_Mode", "rbfGamma",
			"Unknown_Value_Learning_Rate", "Boundary_Points_Per_Edge",
			"Neurons_Per_Layer", "Hidden_Layers", "Learning_Rate", "Min_Learning_Rate",
			"RAD_Start_Fraction", "Unknown_Value_Start_Fraction",
			"Data_Warmup_Fraction", "PDE_Ramp_Fraction", "Data_Weight",
			"Fixed_Collocation", "LBFGS_Steps", "LBFGS_History", "LBFGS_Tol",
			"Subnetwork_Hidden_Layers", "Subnetwork_Neurons_Per_Layer",
			"Subnetwork_Activation_Mode", "Include_Hessian", "Include_Laplacian",
			"LBFGS_Freeze_Constants", "LBFGS_Fresh_Uniform",
			"Adaptive_Data_Weight", "Rebalance_Equations",
			"RAD_Interval", "Rebalance_Interval",
			"RAD_Candidate_Multiplier", "RAD_Min_Candidates",
			"Seed", "Eval_Grid_Points"
		};
		if (auto* assign = dynamic_cast<Assignment*>(statement.get()))
		{
			if (assign->var && !knownNetworkVars.count(assign->var->name))
			{
				std::cerr << "WARNING (Line " << assign->lineNum
				          << ") - Unknown NETWORK_VARIABLES key '"
				          << assign->var->name << "' (ignored).\n";
			}
		}
		statement->evaluate();
		if (environment.find("Points_Per_Batch") != environment.end())
		{
			config.pointsPerBatch = static_cast<int>(GetNumericValue(environment["Points_Per_Batch"]));
			config.pointsPerBatch = std::max(1, config.pointsPerBatch);
		}
		if (environment.find("Epochs") != environment.end())
		{
			config.maxEpochs = static_cast<int>(GetNumericValue(environment["Epochs"]));
			config.maxEpochs = std::max(1, config.maxEpochs);
		}
		if (environment.find("omega0") != environment.end())
		{
			config.omega0 = GetNumericValue(environment["omega0"]);
			config.omega0 = std::max(0.00001, config.omega0);
		}
		if (environment.find("Activation_Mode") != environment.end())
		{
			config.activationMode = GetNumericValue(environment["Activation_Mode"]);
			if (config.activationMode < 1 || config.activationMode > 2) config.activationMode = 2;
		}
		if (environment.find("rbfGamma") != environment.end())
		{
			config.rbfGamma = GetNumericValue(environment["rbfGamma"]);
		}
		if (environment.find("Unknown_Value_Learning_Rate") != environment.end())
		{
			config.trainableConstantLr = GetNumericValue(environment["Unknown_Value_Learning_Rate"]);
			config.trainableConstantLr = std::max(1e-10, config.trainableConstantLr);
		}
		if (environment.find("Boundary_Points_Per_Edge") != environment.end())
		{
			config.boundaryPointsPerEdge = static_cast<int>(GetNumericValue(environment["Boundary_Points_Per_Edge"]));
			config.boundaryPointsPerEdge = std::max(1, config.boundaryPointsPerEdge);
		}
		if (environment.count("Neurons_Per_Layer"))
		{
			int neurons = static_cast<int>(GetNumericValue(environment["Neurons_Per_Layer"]));
			int layerCount = environment.count("Hidden_Layers") ? static_cast<int>(GetNumericValue(environment["Hidden_Layers"])) : 2;
			neurons = std::max(1, neurons);
			layerCount = std::max(1, layerCount);
			config.hiddenLayers = std::vector<int>(layerCount, neurons);
		}
		if (environment.find("Learning_Rate") != environment.end())
		{
			config.learningRate = GetNumericValue(environment["Learning_Rate"]);
			config.learningRate = std::max(1e-10, config.learningRate);
		}
		if (environment.find("Min_Learning_Rate") != environment.end())
		{
			config.minLr = GetNumericValue(environment["Min_Learning_Rate"]);
			config.minLr = std::max(1e-12, config.minLr);
		}
		if (environment.find("RAD_Start_Fraction") != environment.end())
		{
			config.radStart = std::clamp(GetNumericValue(environment["RAD_Start_Fraction"]), 0.0, 1.0);
		}
		if (environment.find("Unknown_Value_Start_Fraction") != environment.end())
		{
			config.trainableConstantStart = std::clamp(GetNumericValue(environment["Unknown_Value_Start_Fraction"]), 0.0, 1.0);
		}
		if (environment.find("Data_Warmup_Fraction") != environment.end())
		{
			config.dataWarmupFraction = std::clamp(GetNumericValue(environment["Data_Warmup_Fraction"]), 0.0, 0.99);
		}
		if (environment.find("PDE_Ramp_Fraction") != environment.end())
		{
			config.pdeRampFraction = std::clamp(GetNumericValue(environment["PDE_Ramp_Fraction"]), 0.0, 0.99);
		}
		if (environment.find("Data_Weight") != environment.end())
		{
			config.dataWeight = std::max(0.0, GetNumericValue(environment["Data_Weight"]));
		}
		if (environment.find("Fixed_Collocation") != environment.end())
		{
			config.fixedCollocation = (GetNumericValue(environment["Fixed_Collocation"]) != 0.0);
		}
		if (environment.find("LBFGS_Steps") != environment.end())
		{
			config.lbfgsSteps = std::max(0, static_cast<int>(GetNumericValue(environment["LBFGS_Steps"])));
		}
		if (environment.find("LBFGS_History") != environment.end())
		{
			config.lbfgsHistory = std::max(1, static_cast<int>(GetNumericValue(environment["LBFGS_History"])));
		}
		if (environment.find("LBFGS_Tol") != environment.end())
		{
			config.lbfgsTol = std::max(1e-15, GetNumericValue(environment["LBFGS_Tol"]));
		}
		if (environment.find("Subnetwork_Hidden_Layers") != environment.end())
		    config.subnetworkHiddenLayers = std::max(1, static_cast<int>(GetNumericValue(environment["Subnetwork_Hidden_Layers"])));
		if (environment.find("Subnetwork_Neurons_Per_Layer") != environment.end())
		    config.subnetworkNeuronsPerLayer = std::max(1, static_cast<int>(GetNumericValue(environment["Subnetwork_Neurons_Per_Layer"])));
		if (environment.find("Subnetwork_Activation_Mode") != environment.end())
		{
		    int m = static_cast<int>(GetNumericValue(environment["Subnetwork_Activation_Mode"]));
		    config.subnetworkActivationMode = (m == 1 || m == 2) ? m : 2;
		}
		if (environment.find("Include_Hessian") != environment.end())
		    config.includeHessian = (GetNumericValue(environment["Include_Hessian"]) != 0.0);
		if (environment.find("Include_Laplacian") != environment.end())
		    config.includeLaplacian = (GetNumericValue(environment["Include_Laplacian"]) != 0.0);
		if (environment.find("LBFGS_Freeze_Constants") != environment.end())
			config.lbfgsFreezeConstants = (GetNumericValue(environment["LBFGS_Freeze_Constants"]) != 0.0);
		if (environment.find("LBFGS_Fresh_Uniform") != environment.end())
			config.lbfgsFreshUniform = (GetNumericValue(environment["LBFGS_Fresh_Uniform"]) != 0.0);
		if (environment.find("Adaptive_Data_Weight") != environment.end())
			config.adaptiveDataWeight = (GetNumericValue(environment["Adaptive_Data_Weight"]) != 0.0);
		if (environment.find("Rebalance_Equations") != environment.end())
			config.rebalanceEquations = (GetNumericValue(environment["Rebalance_Equations"]) != 0.0);
		if (environment.find("RAD_Interval") != environment.end())
			config.rarInterval = std::max(1, static_cast<int>(GetNumericValue(environment["RAD_Interval"])));
		if (environment.find("Rebalance_Interval") != environment.end())
			config.rebalanceInterval = std::max(1, static_cast<int>(GetNumericValue(environment["Rebalance_Interval"])));
		if (environment.find("RAD_Candidate_Multiplier") != environment.end())
			config.rarCandidateMultiplier = std::max(1, static_cast<int>(GetNumericValue(environment["RAD_Candidate_Multiplier"])));
		if (environment.find("RAD_Min_Candidates") != environment.end())
			config.rarMinCandidates = std::max(1, static_cast<int>(GetNumericValue(environment["RAD_Min_Candidates"])));
		if (environment.find("Seed") != environment.end())
			config.seed = static_cast<int64_t>(std::llround(GetNumericValue(environment["Seed"])));
		if (environment.find("Eval_Grid_Points") != environment.end())
			config.evalGridPoints = std::max(0, static_cast<int>(GetNumericValue(environment["Eval_Grid_Points"])));
	}
	if (index == startIdx) index++;
}

void ParseBoundarySection(const std::vector<Token>& tokens, int& index, ProblemConfig& config, std::vector<BoundarySpec>& targetSpecs)
{
	if (index >= tokens.size()) return;

	BoundarySpec spec;
	spec.lineNum = tokens[index].lineNumber;

	if (tokens[index].type == DERIVATIVE)
	{
		index++;
		if (index < tokens.size() && tokens[index].type == NUMBER)
		{
			spec.derivativeOrder = std::stoi(tokens[index].value);
			index++;
		}
		else
		{
			spec.derivativeOrder = 1;
		}
	
		if (index >= tokens.size() || tokens[index].type != VARIABLE)
		{
			ThrowError("Expected function name in boundary derivative", 1, spec.lineNum);
			return;
		}
		spec.functionName = tokens[index].value;
		index++;
	
		if (index >= tokens.size() || tokens[index].type != DIVIDE)
		{
			ThrowError("Expected '/' in boundary derivative", 1, spec.lineNum);
			return;
		}
		index++;
	
		if (index >= tokens.size() || tokens[index].type != DERIVATIVE)
		{
			ThrowError("Expected 'd' after '/' in boundary derivative", 1, spec.lineNum);
			return;
		}
		index++;
	
		if (index >= tokens.size() || tokens[index].type != VARIABLE)
		{
			ThrowError("Expected differential variable in boundary derivative", 1, spec.lineNum);
			return;
		}
	
		auto diffs = ParseDerivativeDenominator(tokens[index].value, spec.derivativeOrder, config.inputNames, spec.lineNum);
		for (size_t k = 1; k < diffs.size(); ++k)
		{
			if (diffs[k] != diffs[0])
			{
				ThrowError("Boundary derivative must be along a single input axis", 1, spec.lineNum);
				return;
			}
		}
		spec.inputVar = diffs[0];
		index++;
	}
	else if (tokens[index].type == VARIABLE)
	{
		spec.derivativeOrder = 0;
		spec.functionName = tokens[index].value;
		index++;
	}
	else
	{
		index++;
		return;
	}
	
	if (index >= tokens.size() || tokens[index].type != LEFT_PAREN)
	{
		ThrowError("Expected '(' in boundary condition", 1, spec.lineNum);
		return;
	}
	index++;

	while (index < tokens.size() && tokens[index].type != RIGHT_PAREN)
	{
		if (tokens[index].type == COMMA) { index++; continue; }
		
		BoundaryAxisSpec axisSpec;
		if (tokens[index].type == MULTIPLY)
		{
			axisSpec.isRange = true;
			axisSpec.isWildcard = true;
			index++;
		}
		else if (tokens[index].type == LEFT_BRACKET)
		{
			axisSpec.isRange = true;
			index++;

			auto minExp = ParseExpression(tokens, ADDITION, index, 0);
			if (!minExp)
			{
				ThrowError("Invalid lower bound in boundary range", 1, spec.lineNum);
				return;
			}
			axisSpec.minVal = GetNumericValue(minExp->evaluate());

			if (index >= tokens.size() || tokens[index].type != COMMA)
			{
				ThrowError("Expected ',' in boundary range", 1, spec.lineNum);
				return;
			}
			index++;

			auto maxExp = ParseExpression(tokens, ADDITION, index, 0);
			if (!maxExp)
			{
				ThrowError("Invalid upper bound in boundary range", 1, spec.lineNum);
				return;
			}
			axisSpec.maxVal = GetNumericValue(maxExp->evaluate());

			if (index >= tokens.size() || tokens[index].type != RIGHT_BRACKET)
			{
				ThrowError("Expected ']' closing boundary range", 1, spec.lineNum);
				return;
			}
			index++;
		}
		else
		{
			auto locExp = ParseExpression(tokens, ADDITION, index, 0);
			if (!locExp)
			{
				ThrowError("Invalid coordinate in boundary range", 1, spec.lineNum);
				return;
			}
			double val = GetNumericValue(locExp->evaluate());
			axisSpec.isRange = false;
			axisSpec.minVal = val;
			axisSpec.maxVal = val;
		}

		spec.axes.push_back(axisSpec);
	}
	
	if (index >= tokens.size() || tokens[index].type != RIGHT_PAREN)
	{
		ThrowError("Expected ')' in boundary condition", 1, spec.lineNum);
		return;
	}
	index++;

	if (index >= tokens.size() || tokens[index].type != EQUALS)
	{
		ThrowError("Expected '=' in boundary condition", 1, spec.lineNum);
		return;
	}
	index++;
	spec.targetExpr = ParseExpression(tokens, ADDITION, index, 0);
	if (!spec.targetExpr)
	{
		ThrowError("Expected target expression after '=' in boundary condition", 1, spec.lineNum);
		return;
	}

	targetSpecs.push_back(std::move(spec));
}


ProblemConfig ParseProblemDefinition(const std::vector<Token>& tokens)
{
	ProblemConfig config;
	vectorFieldAxes.clear();
	environment.clear();
	subnetworkEvaluators.clear();
	InitializeBuiltins();
	SectionState currentState = SEC_NONE;
	int index = 0;

	while (index < tokens.size())
	{
		if (tokens[index].type == VARIABLE && index+1<tokens.size() && tokens[index + 1].type == COLON)
		{
			std::string header = tokens[index].value;
			bool isHeader = true;

			if (header == "CONSTANTS") currentState = SEC_CONSTANTS;
			else if (header == "INPUTS") currentState = SEC_INPUTS;
			else if (header == "OUTPUTS") currentState = SEC_OUTPUTS;
			else if (header == "DIFFERENTIAL_EQUATIONS") currentState = SEC_EQUATIONS;
			else if (header == "VECTOR_FIELDS") currentState = SEC_VECTORFIELDS;
			else if (header == "NETWORK_VARIABLES") currentState = SEC_NETWORKVARS;
			else if (header == "BOUNDARY_CONDITIONS" || header == "BOUNDARY_POINTS") currentState = SEC_BOUNDARIES;
			else if (header == "DATA") currentState = SEC_DATA;
			else if (header == "SUBNETWORKS") currentState = SEC_SUBNETWORKS;
			else isHeader = false;

			if (isHeader) 
			{
				index+= 2;
				continue;
			}
			
		}

		switch (currentState)
		{
			case SEC_CONSTANTS:
				ParseConstantSection(tokens, index, config);
				break;
			case SEC_INPUTS:
				ParseInputSection(tokens, index, config);
				break;
			case SEC_OUTPUTS:
				ParseOutputSection(tokens, index, config);
				break;
			case SEC_EQUATIONS:
				ParseEquationSection(tokens, index, config);
				break;
			case SEC_VECTORFIELDS:
				ParseVectorFieldSection(tokens, index, config);
				break;
			case SEC_NETWORKVARS:
				ParseNetworkVarSection(tokens, index, config);
				break;
			case SEC_BOUNDARIES:
				ParseBoundarySection(tokens, index, config, config.boundarySpecs);
				break;
			case SEC_DATA:
				ParseBoundarySection(tokens, index, config, config.dataSpecs);
				break;
			case SEC_SUBNETWORKS:
				ParseSubnetworkSection(tokens, index, config);
				break;
			default:
				index++;
				break;
		}
	}
	return config;
}