#pragma once
#include <iostream>
#include <string>
#include <vector>
#include "error.h"


const std::string allowedVariableFirstLetters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
const std::string digits = "1234567890";
const std::string allowedVariableCharacters = allowedVariableFirstLetters + digits + "_";

std::string RemoveSpaces(const std::string& input)
{
	std::string newStr = "";
	for (int i = 0; i < input.size(); i++)
	{
		if (input[i] != ' ') newStr += input[i];
	}
	return newStr;
}

enum TokenType {
	NULLTYPE,
	VARIABLE,
	EQUALS,
	LEFT_PAREN,
	LEFT_BRACE,
	LEFT_BRACKET,
	RIGHT_PAREN,
	RIGHT_BRACE,
	RIGHT_BRACKET,
	PLUS,
	MINUS,
	MULTIPLY,
	DIVIDE,
	POWER,
	COMMA,
	DOT,
	MODULO,
	ERROR,
	SPACE,
	NUMBER,
	DERIVATIVE,
	COLON,
	UNKNOWN,
	LESS,
	GREATER,
	LESSEQUAL,
	GREATEREQUAL
};

TokenType GetTokenTypeFromString(const std::string& input)
{
	if (input == "null")
	{
		return NULLTYPE;
	}
	if (input == "=")
	{
		return EQUALS;
	}
	if (input == "(")
	{
		return LEFT_PAREN;
	}
	if (input == "{")
	{
		return LEFT_BRACE;
	}
	if (input == "[")
	{
		return LEFT_BRACKET;
	}
	if (input == ")")
	{
		return RIGHT_PAREN;
	}
	if (input == "}")
	{
		return RIGHT_BRACE;
	}
	if (input == "]")
	{
		return RIGHT_BRACKET;
	}
	if (input == "+")
	{
		return PLUS;
	}
	if (input == "-")
	{
		return MINUS;
	}
	if (input == "*")
	{
		return MULTIPLY;
	}
	if (input == "/")
	{
		return DIVIDE;
	}
	if (input == ",")
	{
		return COMMA;
	}
	if (input == ".")
	{
		return DOT;
	}
	if (input == "%")
	{
		return MODULO;
	}
	if (input == " " || input == "\t")
	{
		return SPACE;
	}
	if (input == ":")
	{
		return COLON;
	}
	if (input == "<")
	{
		return TokenType::LESS;
	}
	if (input == ">")
	{
		return TokenType::GREATER;
	}
	if (input == "?")
	{
		return UNKNOWN;
	}
	if (input == "^")
	{
		return POWER;
	}
	

	if (allowedVariableFirstLetters.find(input[0]) == std::string::npos && digits.find(input[0]) == std::string::npos)//if this is not a number or a variable
	{
		return ERROR;// update this line so that it allows numbers to be detected as numbers
	}
	for (int i = 0; i < input.size(); i++)
	{
		if (allowedVariableCharacters.find(input[i]) == std::string::npos) return ERROR;
	}
	for (int i = 0; i < input.size(); i++)
	{
		if (digits.find(input[i]) == std::string::npos) return VARIABLE;
	}
	
	return NUMBER;
}

struct Token {
	TokenType type = NULLTYPE;
	int lineNumber = 0;
	int firstChar = 0;
	int lastCharExclusive = 0;
	std::string value;
};

void PrintToken(Token token)
{
	std::cout << "Type: " << token.type << " Line Number: " << token.lineNumber << " Range (inc, exc): (" << token.firstChar << ", " << token.lastCharExclusive << ")" << std::endl;
}

std::vector<Token> CombineNeighboringTokens(const std::vector<Token>& inputTokens)
{
	std::vector<Token> modifiedList = inputTokens;

	for (int i = 0; i < modifiedList.size(); i++)
	{
		if (i > 0 && i + 1 < modifiedList.size() && modifiedList[i].type == DOT && modifiedList[i - 1].type == NUMBER && modifiedList[i + 1].type == NUMBER)
		{
			modifiedList[i - 1].value = modifiedList[i - 1].value + "." + modifiedList[i + 1].value;
			modifiedList[i].type = SPACE;
			modifiedList[i + 1].type = SPACE;
		}
		else if (i > 0 && i + 1 < modifiedList.size() && modifiedList[i].type == LESS && modifiedList[i + 1].type == EQUALS)
		{
			modifiedList[i].type = TokenType::LESSEQUAL;
			modifiedList[i + 1].type = SPACE;
		}
		else if (i > 0 && i + 1 < modifiedList.size() && modifiedList[i].type == GREATER && modifiedList[i + 1].type == EQUALS)
		{
			modifiedList[i].type = TokenType::GREATEREQUAL;
			modifiedList[i + 1].type = SPACE;
		}
	}

	std::vector<Token> outList;
	for (int i = 0; i < modifiedList.size(); i++)
	{
		if (modifiedList[i].type != SPACE) outList.push_back(modifiedList[i]);
	}
	return outList;
}

bool MatchesDerivativeNumerator(const std::string& line, size_t start)
{
	if (start >= line.size() || line[start] != 'd') return false;
	size_t p = start + 1;

	while (p < line.size() && std::isdigit(static_cast<unsigned char>(line[p])))
	{
		p++;
	}

	if (p >= line.size() || allowedVariableFirstLetters.find(line[p]) == std::string::npos)
	{
		return false;
	}
	while (p < line.size() && allowedVariableCharacters.find(line[p]) != std::string::npos)
	{
		p++;
	}

	while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) p++;
	if (p >= line.size() || line[p] != '/') return false;
	p++;

	while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) p++;
	if (p >= line.size() || line[p] != 'd') return false;
	p++;
	return p < line.size() && allowedVariableFirstLetters.find(line[p]) != std::string::npos;
}

std::vector<Token> TokenizeLine(std::string line, int lineNumber)
{
	std::string currentTokenString = "";
	std::vector<Token> tokens;
	int firstChar = 0;
	int i = 0;
	bool expectingDenominatorD = false;

	auto flushCurrentToken = [&](int endPos)
	{
		if (!currentTokenString.empty())
		{
			Token previousToken;
			previousToken.type = GetTokenTypeFromString(currentTokenString);
			previousToken.lineNumber = lineNumber;
			previousToken.firstChar = firstChar;
			previousToken.lastCharExclusive = endPos;
			previousToken.value = currentTokenString;
			tokens.push_back(previousToken);
			currentTokenString = "";
		}
	};

	while (i < static_cast<int>(line.size()))
	{
		
		// 1. Strip '#' and '//' comments to end of line
		if (line[i] == '#' || (line[i] == '/' && i + 1 < static_cast<int>(line.size()) && line[i + 1] == '/'))
		{
			flushCurrentToken(i);
			break;
		}

		// 2. Scan full numeric literals (including decimals and scientific notation)
		bool startsDigit = std::isdigit(static_cast<unsigned char>(line[i]));
		bool startsLeadingDot = (line[i] == '.' && i + 1 < static_cast<int>(line.size()) &&
		                         std::isdigit(static_cast<unsigned char>(line[i + 1])));
		if (currentTokenString.empty() && (startsDigit || startsLeadingDot))
		{
			size_t numEnd = i;
			while (numEnd < line.size() && std::isdigit(static_cast<unsigned char>(line[numEnd])))
			{
				numEnd++;
			}
			if (numEnd < line.size() && line[numEnd] == '.')
			{
				numEnd++;
				while (numEnd < line.size() && std::isdigit(static_cast<unsigned char>(line[numEnd])))
				{
					numEnd++;
				}
			}
			if (numEnd < line.size() && (line[numEnd] == 'e' || line[numEnd] == 'E'))
			{
				size_t expPos = numEnd + 1;
				if (expPos < line.size() && (line[expPos] == '+' || line[expPos] == '-'))
				{
					expPos++;
				}
				if (expPos < line.size() && std::isdigit(static_cast<unsigned char>(line[expPos])))
				{
					numEnd = expPos;
					while (numEnd < line.size() && std::isdigit(static_cast<unsigned char>(line[numEnd])))
					{
						numEnd++;
					}
				}
			}

			Token numToken;
			numToken.type = NUMBER;
			numToken.lineNumber = lineNumber;
			numToken.firstChar = i;
			numToken.lastCharExclusive = static_cast<int>(numEnd);
			numToken.value = line.substr(i, numEnd - i);
			tokens.push_back(numToken);

			i = static_cast<int>(numEnd);
			firstChar = i;
			continue;
		}

		// 3. Detect derivative 'd' only when matching d<order>?<var>/d<var>
		bool isDerivativeD = false;
		if (currentTokenString.empty() && line[i] == 'd')
		{
			if (expectingDenominatorD && !tokens.empty() && tokens.back().type == DIVIDE)
			{
				isDerivativeD = true;
				expectingDenominatorD = false;
			}
			else if (MatchesDerivativeNumerator(line, i))
			{
				isDerivativeD = true;
				expectingDenominatorD = true;
			}
		}

		TokenType nextCharToAdd = isDerivativeD ? DERIVATIVE : GetTokenTypeFromString(std::string(1, line[i]));

		if (nextCharToAdd != VARIABLE && nextCharToAdd != NUMBER && nextCharToAdd != ERROR)
		{
			flushCurrentToken(i);
			if (nextCharToAdd != SPACE)
			{
				Token thisToken;
				thisToken.type = nextCharToAdd;
				thisToken.lineNumber = lineNumber;
				thisToken.firstChar = i;
				thisToken.lastCharExclusive = i + 1;
				thisToken.value = line.substr(i, 1);
				tokens.push_back(thisToken);
			}
			firstChar = i + 1;
		}
		else
		{
			currentTokenString += line[i];
		}

		i++;
	}

	flushCurrentToken(static_cast<int>(line.size()));
	return CombineNeighboringTokens(tokens);
}

