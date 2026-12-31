#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "matrix.h"
#include "parser.h"

namespace CsvData
{
struct LineError : public std::runtime_error
{
    int lineNum;
    LineError(int line, const std::string& msg)
        : std::runtime_error(msg), lineNum(line) {}
};

struct LineEntry
{
    int lineNum = 0;
    std::string raw;
};

struct TargetMapping
{
    int colIdx = -1;
    int functionIndex = -1;
    int derivativeOrder = 0;
    int derivativeAxis = -1;
};

inline std::string trim(const std::string& s)
{
    size_t start = s.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) return "";
    size_t end = s.find_last_not_of(" \t\r\n");
    return s.substr(start, end - start + 1);
}

inline std::string stripUtf8Bom(const std::string& s)
{
    if (s.size() >= 3 &&
        static_cast<unsigned char>(s[0]) == 0xEF &&
        static_cast<unsigned char>(s[1]) == 0xBB &&
        static_cast<unsigned char>(s[2]) == 0xBF)
    {
        return s.substr(3);
    }
    return s;
}

inline std::vector<std::string> splitCsvLine(const std::string& rawLine)
{
    std::string line = rawLine;
    if (!line.empty() && line.back() == '\r') line.pop_back();

    std::vector<std::string> fields;
    std::string cur;
    bool inQuotes = false;

    for (size_t i = 0; i < line.size(); ++i)
    {
        char c = line[i];
        if (inQuotes)
        {
            if (c == '"')
            {
                if (i + 1 < line.size() && line[i + 1] == '"')
                {
                    cur.push_back('"');
                    ++i;
                }
                else
                {
                    inQuotes = false;
                }
            }
            else
            {
                cur.push_back(c);
            }
        }
        else
        {
            if (c == '"')
            {
                inQuotes = true;
            }
            else if (c == ',')
            {
                fields.push_back(cur);
                cur.clear();
            }
            else
            {
                cur.push_back(c);
            }
        }
    }
    fields.push_back(cur);
    return fields;
}

inline std::vector<std::string> splitOutsideQuotes(const std::string& s, char delim)
{
    std::vector<std::string> parts;
    std::string cur;
    bool inQuotes = false;

    for (size_t i = 0; i < s.size(); ++i)
    {
        char c = s[i];
        if (c == '"')
        {
            if (inQuotes && i + 1 < s.size() && s[i + 1] == '"')
            {
                cur += "\"\"";
                ++i;
            }
            else
            {
                inQuotes = !inQuotes;
                cur.push_back(c);
            }
        }
        else if (c == delim && !inQuotes)
        {
            parts.push_back(cur);
            cur.clear();
        }
        else
        {
            cur.push_back(c);
        }
    }
    parts.push_back(cur);
    return parts;
}

inline size_t findOutsideQuotes(const std::string& s, const std::string& needle)
{
    bool inQuotes = false;
    for (size_t i = 0; i + needle.size() <= s.size(); ++i)
    {
        char c = s[i];
        if (c == '"')
        {
            if (inQuotes && i + 1 < s.size() && s[i + 1] == '"')
            {
                ++i;
            }
            else
            {
                inQuotes = !inQuotes;
            }
        }
        else if (!inQuotes && s.compare(i, needle.size(), needle) == 0)
        {
            return i;
        }
    }
    return std::string::npos;
}

inline std::string unquoteAndTrim(const std::string& raw)
{
    std::string s = trim(raw);
    if (s.size() >= 2 && s.front() == '"' && s.back() == '"')
    {
        std::string out;
        for (size_t i = 1; i + 1 < s.size(); ++i)
        {
            if (s[i] == '"' && i + 2 < s.size() && s[i + 1] == '"')
            {
                out.push_back('"');
                ++i;
            }
            else
            {
                out.push_back(s[i]);
            }
        }
        return out;
    }
    return s;
}

inline bool tryParseDouble(const std::string& raw, double& out)
{
    std::string s = trim(raw);
    if (s.empty()) return false;
    try
    {
        size_t pos = 0;
        double v = std::stod(s, &pos);
        if (pos != s.size() || !std::isfinite(v)) return false;
        out = v;
        return true;
    }
    catch (...)
    {
        return false;
    }
}

inline bool tryResolveDerivativeTarget(
    const std::string& target,
    const ProblemConfig& config,
    int lineNum,
    int& funcIdxOut,
    int& orderOut,
    int& axisOut,
    bool throwOnBadDerivative)
{
    std::string compact;
    for (char c : target)
    {
        if (c != ' ' && c != '\t') compact.push_back(c);
    }

    size_t slashPos = compact.find('/');
    if (slashPos == std::string::npos) return false;

    std::string numPart = compact.substr(0, slashPos);
    std::string denPart = compact.substr(slashPos + 1);
    if (numPart.size() < 2 || numPart[0] != 'd' || denPart.size() < 2 || denPart[0] != 'd')
    {
        if (throwOnBadDerivative)
            throw LineError(lineNum, "Invalid derivative target '" + target + "'. Use e.g. dtheta/dt or d2x/dt2.");
        return false;
    }

    size_t p = 1;
    while (p < numPart.size() && std::isdigit(static_cast<unsigned char>(numPart[p]))) ++p;
    int order = (p > 1) ? std::stoi(numPart.substr(1, p - 1)) : 1;
    std::string funcName = numPart.substr(p);

    auto fIt = std::find(config.outputNames.begin(), config.outputNames.end(), funcName);
    if (fIt == config.outputNames.end())
    {
        if (throwOnBadDerivative)
            throw LineError(lineNum, "Unknown output function '" + funcName + "' in CSV target '" + target + "'.");
        return false;
    }

    std::vector<std::string> diffs;
    try
    {
        diffs = ParseDerivativeDenominator(denPart.substr(1), order, config.inputNames, lineNum);
    }
    catch (const std::exception& e)
    {
        if (throwOnBadDerivative) throw LineError(lineNum, e.what());
        return false;
    }

    for (size_t k = 1; k < diffs.size(); ++k)
    {
        if (diffs[k] != diffs[0])
        {
            if (throwOnBadDerivative)
                throw LineError(lineNum, "CSV derivative target '" + target + "' must be along a single input axis.");
            return false;
        }
    }

    auto aIt = std::find(config.inputNames.begin(), config.inputNames.end(), diffs[0]);
    if (aIt == config.inputNames.end())
    {
        if (throwOnBadDerivative)
            throw LineError(lineNum, "Unknown input variable '" + diffs[0] + "' in CSV target '" + target + "'.");
        return false;
    }

    funcIdxOut = static_cast<int>(std::distance(config.outputNames.begin(), fIt));
    orderOut = order;
    axisOut = static_cast<int>(std::distance(config.inputNames.begin(), aIt));
    return true;
}

inline std::filesystem::path resolveCsvPath(const std::string& rawPath, const std::string& physicsFilePath)
{
    std::filesystem::path p(rawPath);
    if (p.is_relative())
    {
        std::filesystem::path besidePhysics = std::filesystem::path(physicsFilePath).parent_path() / p;
        if (std::filesystem::exists(besidePhysics)) return besidePhysics;
    }
    return p;
}

inline std::vector<BoundaryBatch> LoadCsvDataBatches(
    const std::vector<LineEntry>& csvLines,
    const std::string& physicsFilePath,
    const ProblemConfig& config)
{
    const int numInputs = static_cast<int>(config.inputNames.size());
    std::vector<BoundaryBatch> allBatches;

    for (const auto& entry : csvLines)
    {
        auto segments = splitOutsideQuotes(entry.raw, '|');
        std::string rawPath = unquoteAndTrim(segments[0]);
        if (rawPath.empty())
            throw LineError(entry.lineNum, "Empty CSV file path in CSV_DATA.");

        std::string mapSegment = (segments.size() >= 2) ? trim(segments[1]) : "";
        int maxRows = 0;

        if (segments.size() >= 3)
        {
            for (const auto& optRaw : splitOutsideQuotes(segments[2], ','))
            {
                std::string opt = trim(optRaw);
                if (opt.empty()) continue;
                size_t eq = opt.find('=');
                if (eq == std::string::npos)
                    throw LineError(entry.lineNum, "Invalid CSV option '" + opt + "'. Expected key=value.");
                std::string key = trim(opt.substr(0, eq));
                std::string val = trim(opt.substr(eq + 1));
                if (key == "max_rows")
                {
                    try
                    {
                        maxRows = std::stoi(val);
                    }
                    catch (...)
                    {
                        throw LineError(entry.lineNum, "Invalid max_rows value '" + val + "'.");
                    }
                    if (maxRows < 0)
                        throw LineError(entry.lineNum, "max_rows must be >= 0.");
                }
                else
                {
                    throw LineError(entry.lineNum, "Unknown CSV option '" + key + "'.");
                }
            }
        }

        std::filesystem::path resolved = resolveCsvPath(rawPath, physicsFilePath);
        std::ifstream file(resolved);
        if (!file.is_open())
            throw LineError(entry.lineNum, "Could not open CSV file: " + resolved.string());

        std::string headerLine;
        if (!std::getline(file, headerLine))
            throw LineError(entry.lineNum, "CSV file is empty: " + resolved.string());

        std::vector<std::string> headers = splitCsvLine(headerLine);
        if (!headers.empty()) headers[0] = stripUtf8Bom(headers[0]);
        std::unordered_map<std::string, int> headerToCol;
        for (size_t c = 0; c < headers.size(); ++c)
        {
            headers[c] = trim(headers[c]);
            if (!headers[c].empty() && headerToCol.find(headers[c]) == headerToCol.end())
                headerToCol[headers[c]] = static_cast<int>(c);
        }

        std::vector<int> inputCols(numInputs, -1);
        std::vector<TargetMapping> targetMaps;

        if (mapSegment.empty())
        {
            // Auto-map columns whose header matches an input, output, or d<out>/d<in>
            for (size_t c = 0; c < headers.size(); ++c)
            {
                const std::string& h = headers[c];
                auto inIt = std::find(config.inputNames.begin(), config.inputNames.end(), h);
                if (inIt != config.inputNames.end())
                {
                    inputCols[std::distance(config.inputNames.begin(), inIt)] = static_cast<int>(c);
                    continue;
                }
                auto outIt = std::find(config.outputNames.begin(), config.outputNames.end(), h);
                if (outIt != config.outputNames.end())
                {
                    targetMaps.push_back({static_cast<int>(c), static_cast<int>(std::distance(config.outputNames.begin(), outIt)), 0, -1});
                    continue;
                }
                int fIdx = -1, order = 0, axis = -1;
                if (tryResolveDerivativeTarget(h, config, entry.lineNum, fIdx, order, axis, false))
                {
                    targetMaps.push_back({static_cast<int>(c), fIdx, order, axis});
                }
            }
        }
        else
        {
            for (const auto& pairRaw : splitOutsideQuotes(mapSegment, ','))
            {
                std::string pair = trim(pairRaw);
                if (pair.empty()) continue;

                size_t arrow = findOutsideQuotes(pair, "->");
                if (arrow == std::string::npos)
                    throw LineError(entry.lineNum, "Invalid CSV mapping '" + pair + "'. Expected column->target.");

                std::string csvCol = unquoteAndTrim(pair.substr(0, arrow));
                std::string target = trim(pair.substr(arrow + 2));

                std::string lowerTarget = target;
                std::transform(lowerTarget.begin(), lowerTarget.end(), lowerTarget.begin(),
                               [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
                if (lowerTarget.empty() || lowerTarget == "ignore") continue;

                auto hIt = headerToCol.find(csvCol);
                if (hIt == headerToCol.end())
                    throw LineError(entry.lineNum, "CSV column '" + csvCol + "' not found in " + resolved.string());
                int colIdx = hIt->second;

                auto inIt = std::find(config.inputNames.begin(), config.inputNames.end(), target);
                if (inIt != config.inputNames.end())
                {
                    int ax = static_cast<int>(std::distance(config.inputNames.begin(), inIt));
                    if (inputCols[ax] != -1)
                        throw LineError(entry.lineNum, "Input '" + target + "' is mapped more than once.");
                    inputCols[ax] = colIdx;
                    continue;
                }

                auto outIt = std::find(config.outputNames.begin(), config.outputNames.end(), target);
                if (outIt != config.outputNames.end())
                {
                    targetMaps.push_back({colIdx, static_cast<int>(std::distance(config.outputNames.begin(), outIt)), 0, -1});
                    continue;
                }

                int fIdx = -1, order = 0, axis = -1;
                tryResolveDerivativeTarget(target, config, entry.lineNum, fIdx, order, axis, true);
                targetMaps.push_back({colIdx, fIdx, order, axis});
            }
        }

        for (int d = 0; d < numInputs; ++d)
        {
            if (inputCols[d] == -1)
                throw LineError(entry.lineNum, "CSV file '" + resolved.string() + "' is missing a column mapping for input '" + config.inputNames[d] + "'.");
        }
        if (targetMaps.empty())
            throw LineError(entry.lineNum, "CSV file '" + resolved.string() + "' has no mapped output/derivative target columns.");

        using Key = std::tuple<int, int, int>;
        std::map<Key, std::pair<std::vector<std::vector<double>>, std::vector<double>>> buckets;

        std::string rowLine;
        std::vector<double> pt(numInputs, 0.0);
        while (std::getline(file, rowLine))
        {
            if (trim(rowLine).empty()) continue;
            std::vector<std::string> fields = splitCsvLine(rowLine);

            bool validInputs = true;
            for (int d = 0; d < numInputs; ++d)
            {
                int col = inputCols[d];
                if (col >= static_cast<int>(fields.size()) || !tryParseDouble(fields[col], pt[d]))
                {
                    validInputs = false;
                    break;
                }
            }
            if (!validInputs) continue;

            for (const auto& tm : targetMaps)
            {
                if (tm.colIdx >= static_cast<int>(fields.size())) continue;
                double targetVal = 0.0;
                if (!tryParseDouble(fields[tm.colIdx], targetVal)) continue;

                Key key = {tm.functionIndex, tm.derivativeOrder, tm.derivativeAxis};
                auto& bucket = buckets[key];
                bucket.first.push_back(pt);
                bucket.second.push_back(targetVal);
            }
        }

        if (buckets.empty())
            throw LineError(entry.lineNum, "No valid numeric rows found in CSV file: " + resolved.string());

        for (auto& [key, data] : buckets)
        {
            const auto& rawPts = data.first;
            const auto& rawTargets = data.second;
            size_t totalPts = rawPts.size();
            if (totalPts == 0) continue;

            std::vector<size_t> selectedIdx;
            if (maxRows > 0 && totalPts > static_cast<size_t>(maxRows))
            {
                selectedIdx.reserve(maxRows);
                if (maxRows == 1)
                {
                    selectedIdx.push_back(0);
                }
                else
                {
                    for (int k = 0; k < maxRows; ++k)
                    {
                        double t = static_cast<double>(k) / static_cast<double>(maxRows - 1);
                        selectedIdx.push_back(static_cast<size_t>(std::round(t * static_cast<double>(totalPts - 1))));
                    }
                }
            }
            else
            {
                selectedIdx.reserve(totalPts);
                for (size_t k = 0; k < totalPts; ++k) selectedIdx.push_back(k);
            }

            const int numPts = static_cast<int>(selectedIdx.size());
            std::vector<double> inputData(numInputs * numPts, 0.0);
            std::vector<double> targetData(numPts, 0.0);

            for (int p = 0; p < numPts; ++p)
            {
                size_t src = selectedIdx[p];
                for (int d = 0; d < numInputs; ++d)
                {
                    inputData[d * numPts + p] = rawPts[src][d];
                }
                targetData[p] = rawTargets[src];
            }

            auto [functionIndex, order, axis] = key;
            BoundaryBatch batch;
            batch.functionIndex = functionIndex;
            batch.derivativeOrder = order;
            batch.derivativeAxis = axis;
            batch.inputs = Matrix(inputData, numInputs, numPts);
            batch.targets = Matrix(targetData, 1, numPts);
            allBatches.push_back(std::move(batch));
        }
    }

    return allBatches;
}
}