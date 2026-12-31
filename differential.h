#pragma once

#include <cmath>
#include <vector>
#include <memory>
#include <stdexcept>
#include <algorithm>
#include <limits>
#include "matrix.h"

enum OpType{
    ADD,
    SUB,
    MUL,
    DIV,
    SIN,
    COS,
    LN,
    EXP,
    POW,
    TAN,
    SQRT,
    ABS,
    CONSTANT,
    MATMUL,
    NONE,
    TRANSPOSE,
    SUM_COLS,
    SUM_ROWS,
    EXTRACT_ROW,
    INSERT_ROW,
    TANH,
    LESS_OP,
    GREATER_OP,
    LESSEQUAL_OP,
    GREATEREQUAL_OP,
    CONCAT_ROWS,
    EXTRACT_ROWS,
    INSERT_ROWS,
};

class NodeID
{
private:
    int index;
public:
    explicit NodeID()
    {

    }
    explicit NodeID(int newIndex)
    {
        index = newIndex;
    }
    int getIndex() const
    {
        return index;
    }
    bool operator==(NodeID other) const
    {
        return index == other.getIndex();
    }
    bool operator!=(NodeID other) const
    {
        return index != other.getIndex();
    }

};

class Value
{
public:
    NodeID index;
    Value()
    {
        index = NodeID(0);
    }
    explicit Value(int i)
    {
        index = NodeID(i);
    }
    Value operator+(const Value& other) const;
    Value operator-(const Value& other) const;
    Value operator-(double other) const;
    Value operator*(const Value& other) const;
    Value operator*(double other) const;
    Value operator/(const Value& other) const;
    Value operator/(double other) const;
    Value sin() const;
    Value cos() const;
    Value ln() const;
    Value exp() const;
    Value pow(const Value& power) const;
    Value pow(double power) const;
    Value matmul(const Value& r) const;
    Value transpose() const;
    Value sum_cols() const;
    Value sum_rows() const;
    Value extract_row(int rowIdx) const;
    Value insert_row(int totalRows, int rowIdx) const;
    Value select_rows(const std::vector<int>& rowIndices) const;
    Value tanh() const;
    Value operator>(const Value& other) const;
    Value operator<(const Value& other) const;
    Value operator>=(const Value& other) const;
    Value operator<=(const Value& other) const;
    Value tan() const;
    Value sqrt() const;
    Value abs() const;
    Value concat_rows(const Value& bottom) const;
    Value extract_rows(int startRow, int numRows) const;
    Value insert_rows(int totalRows, int startRow) const;
};

class Node
{
public:
    Matrix data;
    Value gradient;
    NodeID parentIndices[2] = {NodeID(0), NodeID(0)};
    OpType op;

    //allow std::vector to move this during reallocation
    Node() = default;
    Node(Node&& other) noexcept = default;
    Node& operator=(Node&& other) noexcept = default;
    Node(const Node& other) = default;
    Node& operator=(const Node& other) = default;
};

inline std::vector<Node> tape;

Value CreateConstant(double ConstantValue)
{
    Node constantNode;
    constantNode.data.setMatrix({ConstantValue}, 1, 1);
    constantNode.op = CONSTANT;
    tape.push_back(constantNode);
    return Value(tape.size() - 1);
}
inline Value CreateZeroMatrixLike(const Matrix& m)
{
    Node node;
    node.data = Matrix(std::vector<double>(m.getSize(), 0.0), m.getRows(), m.getColumns());
    node.op = CONSTANT;
    node.gradient = Value(0);
    tape.push_back(node);
    return Value(tape.size() - 1);
}
inline Value CreateOnesMatrixLike(const Matrix& m)
{
    Node node;
    node.data = Matrix(std::vector<double>(m.getSize(), 1.0), m.getRows(), m.getColumns());
    node.op = CONSTANT;
    node.gradient = Value(0);
    tape.push_back(node);
    return Value(tape.size() - 1);
}

void InitializeTape()
{
    tape.clear();
    tape.reserve(100000);
    CreateConstant(0);
    CreateConstant(1);
}

Value Value::operator+(const Value& other) const
{
    Matrix newData = AddMatrix(tape[this->index.getIndex()].data, tape[other.index.getIndex()].data);
    Node newNode;
    newNode.data = std::move(newData);
    newNode.parentIndices[0] = this->index;
    newNode.parentIndices[1] = other.index;
    newNode.op = ADD;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::operator-(const Value& other) const
{
    Matrix newData = SubtractMatrix(tape[this->index.getIndex()].data, tape[other.index.getIndex()].data);
    Node newNode;
    newNode.data = std::move(newData);
    newNode.parentIndices[0] = this->index;
    newNode.parentIndices[1] = other.index;
    newNode.op = SUB;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::operator-(double other) const
{
    Matrix newData = ScalarAddMatrix(tape[this->index.getIndex()].data, -other);
    Value constant = CreateConstant(other);
    
    Node newNode;
    newNode.data = std::move(newData);
    newNode.parentIndices[0] = this->index;
    newNode.parentIndices[1] = constant.index;
    newNode.op = SUB;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::operator*(const Value& other) const
{
    Matrix newData = HadamardProduct(tape[this->index.getIndex()].data, tape[other.index.getIndex()].data);
    Node newNode;
    newNode.data = std::move(newData);
    newNode.parentIndices[0] = this->index;
    newNode.parentIndices[1] = other.index;
    newNode.op = MUL;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::operator*(double other) const
{
    Matrix newData = ScalarMultiplyMatrix(tape[this->index.getIndex()].data, other);
    Value constant = CreateConstant(other);
    
    Node newNode;
    newNode.data = std::move(newData);
    newNode.parentIndices[0] = this->index;
    newNode.parentIndices[1] = constant.index;
    newNode.op = MUL;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::operator/(const Value& other) const
{
    Matrix newData = DivideMatrix(tape[this->index.getIndex()].data, tape[other.index.getIndex()].data);
    Node newNode;
    newNode.data = std::move(newData);
    newNode.parentIndices[0] = this->index;
    newNode.parentIndices[1] = other.index;
    newNode.op = DIV;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::operator/(double other) const
{
    Matrix newData = ScalarMultiplyMatrix(tape[this->index.getIndex()].data, 1 / other);
    Value constant = CreateConstant(other);
    
    Node newNode;
    newNode.data = std::move(newData);
    newNode.parentIndices[0] = this->index;
    newNode.parentIndices[1] = constant.index;
    newNode.op = DIV;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::operator>(const Value& other) const
{
    Matrix newData = GreaterMatrix(tape[this->index.getIndex()].data, tape[other.index.getIndex()].data);
    Node newNode;
    newNode.data = std::move(newData);
    newNode.parentIndices[0] = this->index;
    newNode.parentIndices[1] = other.index;
    newNode.op = GREATER_OP;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::operator>=(const Value& other) const
{
    Matrix newData = GreaterEqualMatrix(tape[this->index.getIndex()].data, tape[other.index.getIndex()].data);
    Node newNode;
    newNode.data = std::move(newData);
    newNode.parentIndices[0] = this->index;
    newNode.parentIndices[1] = other.index;
    newNode.op = GREATEREQUAL_OP;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::operator<(const Value& other) const
{
    Matrix newData = LessMatrix(tape[this->index.getIndex()].data, tape[other.index.getIndex()].data);
    Node newNode;
    newNode.data = std::move(newData);
    newNode.parentIndices[0] = this->index;
    newNode.parentIndices[1] = other.index;
    newNode.op = LESS_OP;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::operator<=(const Value& other) const
{
    Matrix newData = LessEqualMatrix(tape[this->index.getIndex()].data, tape[other.index.getIndex()].data);
    Node newNode;
    newNode.data = std::move(newData);
    newNode.parentIndices[0] = this->index;
    newNode.parentIndices[1] = other.index;
    newNode.op = LESSEQUAL_OP;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::sin() const
{
    Node newNode;
    newNode.data = std::move(SinMatrix(tape[this->index.getIndex()].data));
    newNode.parentIndices[0] = this->index;
    newNode.op = SIN;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::cos() const
{
    Node newNode;
    newNode.data = std::move(CosMatrix(tape[this->index.getIndex()].data));
    newNode.parentIndices[0] = this->index;
    newNode.op = COS;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::tanh() const
{
    Node newNode;
    newNode.data = std::move(TanhMatrix(tape[this->index.getIndex()].data));
    newNode.parentIndices[0] = this->index;
    newNode.op = TANH;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::ln() const
{
    Node newNode;
    newNode.data = std::move(LnMatrix(tape[this->index.getIndex()].data));
    newNode.parentIndices[0] = this->index;
    newNode.op = LN;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::tan() const
{
    Node newNode;
    newNode.data = std::move(TanMatrix(tape[this->index.getIndex()].data));
    newNode.parentIndices[0] = this->index;
    newNode.op = TAN;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::sqrt() const
{
    Node newNode;
    newNode.data = std::move(SqrtMatrix(tape[this->index.getIndex()].data));
    newNode.parentIndices[0] = this->index;
    newNode.op = SQRT;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::abs() const
{
    Node newNode;
    newNode.data = std::move(AbsMatrix(tape[this->index.getIndex()].data));
    newNode.parentIndices[0] = this->index;
    newNode.op = ABS;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::exp() const
{
    Node newNode;
    newNode.data = std::move(ExpMatrix(tape[this->index.getIndex()].data));
    newNode.parentIndices[0] = this->index;
    newNode.op = EXP;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::pow(const Value& power) const
{
    Node newNode;
    newNode.data = std::move(PowMatrix(tape[this->index.getIndex()].data, tape[power.index.getIndex()].data.getAt(0, 0)));
    newNode.parentIndices[0] = this->index;
    newNode.parentIndices[1] = power.index;
    newNode.op = POW;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::pow(double power) const
{
    Node newNode;
    Value constant = CreateConstant(power);
    newNode.data = std::move(PowMatrix(tape[this->index.getIndex()].data, power));
    newNode.parentIndices[0] = this->index;
    newNode.parentIndices[1] = constant.index;
    newNode.op = POW;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::matmul(const Value& r) const
{
    Matrix answer = MultiplyMatrix(tape[this->index.getIndex()].data, tape[r.index.getIndex()].data);
    Node newNode;
    newNode.data = std::move(answer);
    newNode.parentIndices[0] = this->index;
    newNode.parentIndices[1] = r.index;
    newNode.op = MATMUL;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}

Value Value::transpose() const
{
    Node node;
    node.data = std::move(Transpose(tape[this->index.getIndex()].data));
    node.parentIndices[0] = this->index;
    node.op = TRANSPOSE;
    node.gradient = Value(0);
    tape.push_back(std::move(node));
    return Value(tape.size() - 1);
}

Value Value::sum_cols() const
{
    Node newNode;
    newNode.data = std::move(tape[this->index.getIndex()].data.SumColumns());
    newNode.parentIndices[0] = this->index;
    newNode.op = SUM_COLS;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::sum_rows() const
{
    Node newNode;
    newNode.data = std::move(tape[this->index.getIndex()].data.SumRows());
    newNode.parentIndices[0] = this->index;
    newNode.op = SUM_ROWS;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}

Value Value::extract_row(int rowIdx) const
{
    Node newNode;
    newNode.data = tape[this->index.getIndex()].data.ExtractRow(rowIdx);
    newNode.parentIndices[0] = this->index;
    newNode.parentIndices[1] = NodeID(rowIdx);
    newNode.op = EXTRACT_ROW;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::insert_row(int totalRows, int rowIdx) const
{
    Node newNode;
    newNode.data = tape[this->index.getIndex()].data.InsertRow(totalRows, rowIdx);
    newNode.parentIndices[0] = this->index;
    newNode.parentIndices[1] = NodeID(rowIdx);
    newNode.op = INSERT_ROW;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}
Value Value::select_rows(const std::vector<int>& rowIndices) const
{
    const Matrix& source = tape[this->index.getIndex()].data;
    int sourceRows = source.getRows();
    if (rowIndices.empty())
    {
        throw std::runtime_error("select_rows requires at least one row");
    }

    for (int row : rowIndices)
    {
        if (row < 0 || row >= sourceRows)
        {
            throw std::out_of_range("select_rows: row index out of range");
        }
    }
    int targetRows = rowIndices.size();

    Value result = this->extract_row(rowIndices[0]).insert_row(targetRows, 0);
    for (int i = 1; i < targetRows; i++)
    {
        Value row = this->extract_row(rowIndices[i]);
        Value inserted = row.insert_row(targetRows, i);
        result = result + inserted;
    }
    return result;
}

Value Value::concat_rows(const Value& bottom) const
{
    const Matrix& topMat = tape[this->index.getIndex()].data;
    const Matrix& botMat = tape[bottom.index.getIndex()].data;
    if (topMat.getColumns() != botMat.getColumns())
    {
        throw std::runtime_error("concat_rows: column count mismatch.");
    }

    RowMajorMatrix combined(topMat.getRows() + botMat.getRows(), topMat.getColumns());
    combined.topRows(topMat.getRows()) = topMat.mat;
    combined.bottomRows(botMat.getRows()) = botMat.mat;

    Node newNode;
    newNode.data = Matrix(std::move(combined));
    newNode.parentIndices[0] = this->index;
    newNode.parentIndices[1] = bottom.index;
    newNode.op = CONCAT_ROWS;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}

Value Value::extract_rows(int startRow, int numRows) const
{
    const Matrix& srcMat = tape[this->index.getIndex()].data;
    if (startRow < 0 || numRows <= 0 || startRow + numRows > srcMat.getRows())
    {
        throw std::out_of_range("extract_rows: row range out of bounds.");
    }

    Node newNode;
    newNode.data = Matrix(RowMajorMatrix(srcMat.mat.middleRows(startRow, numRows)));
    newNode.parentIndices[0] = this->index;
    newNode.parentIndices[1] = NodeID(startRow);
    newNode.op = EXTRACT_ROWS;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}

Value Value::insert_rows(int totalRows, int startRow) const
{
    const Matrix& srcMat = tape[this->index.getIndex()].data;
    int numRows = srcMat.getRows();
    if (startRow < 0 || startRow + numRows > totalRows)
    {
        throw std::out_of_range("insert_rows: row range out of bounds.");
    }

    RowMajorMatrix out = RowMajorMatrix::Zero(totalRows, srcMat.getColumns());
    out.middleRows(startRow, numRows) = srcMat.mat;

    Node newNode;
    newNode.data = Matrix(std::move(out));
    newNode.parentIndices[0] = this->index;
    newNode.parentIndices[1] = NodeID(startRow);
    newNode.op = INSERT_ROWS;
    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}

Value registerParam(const Matrix& param)
{
    Node newNode;
    newNode.data = std::move(param);
    newNode.gradient = Value(0);
    newNode.parentIndices[0] = NodeID(0);
    newNode.parentIndices[1] = NodeID(0);
    newNode.op = OpType::NONE;

    tape.push_back(std::move(newNode));
    return Value(tape.size() - 1);
}

Value CollapseGradient(Value grad, int targetRows, int targetCols, int currentRows, int currentCols)
{
    Value result = grad;

    if (targetCols == 1 && currentCols > 1)
    {
        result = result.sum_cols();
    }
    if (targetRows == 1 && currentRows > 1)
    {
        result = result.sum_rows();
    }

    return result;
}



inline bool needsSymbolicGrad(int nodeIdx)
{
    return nodeIdx > 1 && tape[nodeIdx].op != CONSTANT;
}

inline void addSymbolicGrad(int parentIdx, Value grad)
{
    if (!needsSymbolicGrad(parentIdx)) return;
    if (tape[parentIdx].gradient.index.getIndex() == 0)
        tape[parentIdx].gradient = grad;
    else
        tape[parentIdx].gradient = tape[parentIdx].gradient + grad;
}

inline void subSymbolicGrad(int parentIdx, Value grad)
{
    if (!needsSymbolicGrad(parentIdx)) return;
    if (tape[parentIdx].gradient.index.getIndex() == 0)
        tape[parentIdx].gradient = Value(0) - grad;
    else
        tape[parentIdx].gradient = tape[parentIdx].gradient - grad;
}

void backwardstep(int index)
{

    if (tape[index].gradient.index.getIndex() == 0) return;


    const Node& rawNode = tape[index];
    const int p0 = rawNode.parentIndices[0].getIndex();
    const int p1 = rawNode.parentIndices[1].getIndex();
    const Value currentGrad = rawNode.gradient;
    const OpType op = rawNode.op;
    const int curRows = rawNode.data.getRows();
    const int curCols = rawNode.data.getColumns();
    
    switch(op)
    {
        case ADD:
        {
            if (needsSymbolicGrad(p0))
                addSymbolicGrad(p0, CollapseGradient(currentGrad, tape[p0].data.getRows(), tape[p0].data.getColumns(), curRows, curCols));
            if (needsSymbolicGrad(p1))
                addSymbolicGrad(p1, CollapseGradient(currentGrad, tape[p1].data.getRows(), tape[p1].data.getColumns(), curRows, curCols));
            break;
        }
        case SUB:
        {
            if (needsSymbolicGrad(p0))
                addSymbolicGrad(p0, CollapseGradient(currentGrad, tape[p0].data.getRows(), tape[p0].data.getColumns(), curRows, curCols));
            if (needsSymbolicGrad(p1))
                subSymbolicGrad(p1, CollapseGradient(currentGrad, tape[p1].data.getRows(), tape[p1].data.getColumns(), curRows, curCols));
            break;
        }
        case MUL:
        {
            if (needsSymbolicGrad(p0))
                addSymbolicGrad(p0, CollapseGradient(Value(p1) * currentGrad, tape[p0].data.getRows(), tape[p0].data.getColumns(), curRows, curCols));
            if (needsSymbolicGrad(p1))
                addSymbolicGrad(p1, CollapseGradient(Value(p0) * currentGrad, tape[p1].data.getRows(), tape[p1].data.getColumns(), curRows, curCols));
            break;
        }
        case DIV:
        {
            if (needsSymbolicGrad(p0))
                addSymbolicGrad(p0, CollapseGradient(currentGrad / Value(p1), tape[p0].data.getRows(), tape[p0].data.getColumns(), curRows, curCols));
            if (needsSymbolicGrad(p1))
            {
                Value P1(p0), P2(p1);
                subSymbolicGrad(p1, CollapseGradient((P1 / (P2*P2)) * currentGrad, tape[p1].data.getRows(), tape[p1].data.getColumns(), curRows, curCols));
            }
            break;
        }
        case MATMUL:
        {
            if (needsSymbolicGrad(p0))
                addSymbolicGrad(p0, currentGrad.matmul(Value(p1).transpose()));
            if (needsSymbolicGrad(p1))
                addSymbolicGrad(p1, Value(p0).transpose().matmul(currentGrad));
            break;
        }
        case TRANSPOSE:
        {
            if (needsSymbolicGrad(p0))
                addSymbolicGrad(p0, currentGrad.transpose());
            break;
        }
        case SIN:
        {
            if (needsSymbolicGrad(p0))
                addSymbolicGrad(p0, Value(p0).cos() * currentGrad);
            break;
        }
        case COS:
        {
            if (needsSymbolicGrad(p0))
                subSymbolicGrad(p0, Value(p0).sin() * currentGrad);
            break;
        }
        case TAN:
        {
            if (needsSymbolicGrad(p0))
            {
                Value self(index);
                addSymbolicGrad(p0, (Value(1) + (self * self)) * currentGrad);
            }
            break;
        }
        case TANH:
        {
            if (needsSymbolicGrad(p0))
            {
                Value self(index);
                addSymbolicGrad(p0, (Value(1) - (self * self)) * currentGrad);
            }
            break;
        }
        case SQRT:
        {
            if (needsSymbolicGrad(p0))
                addSymbolicGrad(p0, currentGrad / (Value(index)*2.0));
            break;
        }
        case ABS:
        {
            if (needsSymbolicGrad(p0))
            {
                Value signMask = ((Value(p0) >= CreateConstant(0.0)) * 2.0) - 1.0;
                addSymbolicGrad(p0, signMask * currentGrad);
            }
            break;
        }
        case LN:
        {
            if (needsSymbolicGrad(p0))
                addSymbolicGrad(p0, currentGrad / Value(p0));
            break;
        }
        case EXP:
        {
            if (needsSymbolicGrad(p0))
                addSymbolicGrad(p0, currentGrad * Value(index));
            break;
        }
        case POW:
        {
            if (needsSymbolicGrad(p0))
            {
                if (tape[p1].op == CONSTANT)
                {
                    double p = tape[p1].data.getAt(0, 0);
                    Value baseGrad = (p == 2.0) ? (Value(p0) * 2.0) * currentGrad : (Value(p0).pow(p - 1.0) * p) * currentGrad;
                    addSymbolicGrad(p0, baseGrad);
                }
                else
                {
                    Value Base(p0), Power(p1);
                    addSymbolicGrad(p0, Power * Base.pow(Power - CreateConstant(1.0)) * currentGrad);
                }
            }
            if (needsSymbolicGrad(p1))
                addSymbolicGrad(p1, CollapseGradient(Value(index) * Value(p0).ln() * currentGrad, tape[p1].data.getRows(), tape[p1].data.getColumns(), curRows, curCols));
            break;
        }
        case CONSTANT:
        {
            break;
        }
        case GREATER_OP:
        {
            break;
        }
        case LESS_OP:
        {
            break;
        }
        case GREATEREQUAL_OP:
        {
            break;
        }
        case LESSEQUAL_OP:
        {
            break;
        }
        case SUM_COLS:
        {
            if (needsSymbolicGrad(p0))
            {
                int pCols = tape[p0].data.getColumns();
                Node onesNode;
                onesNode.data = Matrix(std::vector<double>(pCols, 1.0), 1, pCols);
                onesNode.op = CONSTANT;
                tape.push_back(std::move(onesNode));
                Value ones(tape.size() - 1);
                addSymbolicGrad(p0, currentGrad.matmul(ones));
            }
            break;
        }
        case SUM_ROWS:
        {
            if (needsSymbolicGrad(p0))
            {
                int pRows = tape[p0].data.getRows();
                Node onesNode;
                onesNode.data = Matrix(std::vector<double>(pRows, 1.0), pRows, 1);
                onesNode.op = CONSTANT;
                tape.push_back(std::move(onesNode));
                Value ones(tape.size() - 1);
                addSymbolicGrad(p0, ones.matmul(currentGrad));
            }
            break;
        }
        case EXTRACT_ROW:
        {
            if (needsSymbolicGrad(p0))
            {
                int parentRows = tape[p0].data.getRows();
                addSymbolicGrad(p0, currentGrad.insert_row(parentRows, p1));
            }
            break;
        }
        case INSERT_ROW:
        {
            if (needsSymbolicGrad(p0))
            {
                addSymbolicGrad(p0, currentGrad.extract_row(p1));
            }
            break;
        }
        case CONCAT_ROWS:
        {
            const int r0 = tape[p0].data.getRows();
            const int r1 = tape[p1].data.getRows();
            if (needsSymbolicGrad(p0))
            {
                addSymbolicGrad(p0, currentGrad.extract_rows(0, r0));
            }
            if (needsSymbolicGrad(p1))
            {
                addSymbolicGrad(p1, currentGrad.extract_rows(r0, r1));
            }
            break;
        }
        case EXTRACT_ROWS:
        {
            if (needsSymbolicGrad(p0))
            {
                int parentRows = tape[p0].data.getRows();
                addSymbolicGrad(p0, currentGrad.insert_rows(parentRows, p1));
            }
            break;
        }
        case INSERT_ROWS:
        {
            if (needsSymbolicGrad(p0))
            {
                int srcRows = tape[p0].data.getRows();
                addSymbolicGrad(p0, currentGrad.extract_rows(p1, srcRows));
            }
            break;
        }
    }
}

void backwardfull(int initialIndex = -1, int stopIndex = 2, bool clearGradients = true)
{
    if (initialIndex == -1)
    {
        initialIndex = tape.size() - 1;
    }
    
    if (clearGradients)
    {
        int size = tape.size();
        for (int i = 0; i < size; i++)//clear previous gradient additions
        {
            tape[i].gradient = Value(0);
        }
    }

    tape[initialIndex].gradient = CreateOnesMatrixLike(tape[initialIndex].data);
    for (int i = initialIndex; i > stopIndex; i--)
    {
        backwardstep(i);
    }
}

Value extractPartial(Value gradMatrixNode, int rowIdx)
{
    return gradMatrixNode.extract_row(rowIdx);
}

void EvaluateNodeForward(int index)
{
    Node& node = tape[index];
    int p0 = node.parentIndices[0].getIndex();
    int p1 = node.parentIndices[1].getIndex();

    switch (node.op)
    {
        case ADD:
            AddMatrix(tape[p0].data, tape[p1].data, node.data);
            break;
        case SUB:
            SubtractMatrix(tape[p0].data, tape[p1].data, node.data);
            break;
        case MUL:
            HadamardProduct(tape[p0].data, tape[p1].data, node.data);
            break;
        case DIV:
             DivideMatrix(tape[p0].data, tape[p1].data, node.data);
            break;
        case MATMUL:
            MultiplyMatrix(tape[p0].data, tape[p1].data, node.data);
            break;
        case SIN:
            SinMatrix(tape[p0].data, node.data);
            break;
        case COS:
            CosMatrix(tape[p0].data, node.data);
            break;
        case TANH:
            TanhMatrix(tape[p0].data, node.data);
            break;
        case POW:
            PowMatrix(tape[p0].data, tape[p1].data.getAt(0, 0), node.data);
            break;
        case SUM_COLS:
            tape[p0].data.SumColumns(node.data);
            break;
        case SUM_ROWS:
            tape[p0].data.SumRows(node.data);
            break;
        case EXTRACT_ROW:
            tape[p0].data.ExtractRow(p1, node.data);
            break;
        case INSERT_ROW:
            tape[p0].data.InsertRow(node.data.getRows(), p1, node.data);
            break;
        case TRANSPOSE:
            Transpose(tape[p0].data, node.data);
            break;
        case LN:
            LnMatrix(tape[p0].data, node.data);
            break;
        case EXP:
            ExpMatrix(tape[p0].data, node.data);
            break;
        case LESS_OP:
            LessMatrix(tape[p0].data, tape[p1].data, node.data);
            break;
        case GREATER_OP:
            GreaterMatrix(tape[p0].data, tape[p1].data, node.data);
            break;
        case LESSEQUAL_OP:
            LessEqualMatrix(tape[p0].data, tape[p1].data, node.data);
            break;
        case GREATEREQUAL_OP:
            GreaterEqualMatrix(tape[p0].data, tape[p1].data, node.data);
            break;
        case TAN:  TanMatrix(tape[p0].data, node.data);  break;
        case SQRT: SqrtMatrix(tape[p0].data, node.data); break;
        case ABS:  AbsMatrix(tape[p0].data, node.data);  break;
        case CONCAT_ROWS:
        {
            const int r0 = tape[p0].data.getRows();
            const int r1 = tape[p1].data.getRows();
            node.data.mat.topRows(r0) = tape[p0].data.mat;
            node.data.mat.bottomRows(r1) = tape[p1].data.mat;
            break;
        }
        case EXTRACT_ROWS:
        {
            const int numRows = node.data.getRows();
            node.data.mat = tape[p0].data.mat.middleRows(p1, numRows);
            break;
        }
        case INSERT_ROWS:
        {
            const int srcRows = tape[p0].data.getRows();
            node.data.mat.setZero();
            node.data.mat.middleRows(p1, srcRows) = tape[p0].data.mat;
            break;
        }
        
        case CONSTANT:
        case NONE:
            break;
    }
}

struct PointConstraint
{
    int functionIndex;
    int derivativeOrder;
    int derivativeAxis;
    std::vector<double> location;
    std::vector<double> normLocation;
    double targetValue;
};

class BoundaryConnection 
{
private:
    int numInputs;
    int numOutputs;
    double rbfGamma;
    Matrix inputDiagonal;
    Matrix sShift;

    //grouped by the output function's index
    std::vector<std::vector<PointConstraint>> constraintsPerOutput;
    std::vector<Matrix> mInvPerOutput;
    std::vector<double> gammaPerOutput;

    Value evalSupportBasis(const std::vector<Value>& inputs, const PointConstraint& c, double gamma) const
    {
        Value distSq = CreateConstant(0.0);
        for (int d = 0; d < numInputs; ++d)
        {
            Value diff = inputs[d] - c.normLocation[d];
            distSq = distSq + (diff * diff);
        }
        Value phi = (distSq * (-gamma)).exp();
        if (c.derivativeOrder == 0) return phi;

        Value dx = inputs[c.derivativeAxis] - c.normLocation[c.derivativeAxis];
        if (c.derivativeOrder == 1) return dx * phi;
        if (c.derivativeOrder == 2) return (dx * dx) * phi;
        
        throw std::runtime_error("Support derivative order > 2 not implemented.");
    }

    static double evalSupportDerivative(const std::vector<double>& x, const PointConstraint& basis, int order, int axis, double gamma, double diagScale)
    {
        double r2 = 0.0;
        for (size_t d = 0; d < x.size(); ++d)
        {
            double diff = x[d] - basis.normLocation[d];
            r2 += diff * diff;
        }
        double phi = std::exp(-gamma * r2);

        double dx_i = (order > 0) ? (x[axis] - basis.normLocation[axis]) : 0.0;
        double dx_k = (basis.derivativeOrder > 0) ? (x[basis.derivativeAxis] - basis.normLocation[basis.derivativeAxis]) : 0.0;

        double rawDeriv = 0.0;
        if (basis.derivativeOrder == 0)
        {
            if (order == 0) rawDeriv = phi;
            if (order == 1) rawDeriv = -2.0 * gamma * dx_i * phi;
            if (order == 2) rawDeriv = (4.0 * gamma * gamma * dx_i * dx_i - 2.0 * gamma) * phi;
        }
        else if (basis.derivativeOrder == 1)
        {
            if (order == 0) rawDeriv = dx_k * phi;
            if (order == 1)
            {
                 rawDeriv = (axis == basis.derivativeAxis) ? (1.0-2.0 * gamma * dx_k * dx_k) * phi : (-2.0 * gamma * dx_k * dx_i) * phi;
            }
            if (order == 2) 
            {
                rawDeriv = (axis == basis.derivativeAxis) ? (-6.0 * gamma * dx_k + 4.0 * gamma * gamma * dx_k * dx_k * dx_k) * phi : dx_k * (4.0 * gamma * gamma * dx_i * dx_i - 2.0 * gamma) * phi;
            }
        }
        else if (basis.derivativeOrder == 2)
        {
            if (order == 0) rawDeriv = dx_k * dx_k * phi;
            if (order == 1)
            {
                 rawDeriv = (axis == basis.derivativeAxis) ? (2.0 * dx_k-2.0 * gamma * dx_k * dx_k * dx_k) * phi : (-2.0 * gamma * dx_k * dx_k * dx_i) * phi;
            }
            if (order == 2) 
            {
                rawDeriv = (axis == basis.derivativeAxis) ? (2.0 - 10.0 * gamma * dx_k * dx_k + 4.0 * gamma * gamma * dx_k * dx_k * dx_k * dx_k) * phi : dx_k * dx_k * (4.0 * gamma * gamma * dx_i * dx_i - 2.0 * gamma) * phi;
            }
        }
        else
        {
            throw std::runtime_error("Support derivative order > 2 not implemented.");
        }
        if (order == 1) return rawDeriv * diagScale;
        if (order == 2) return rawDeriv * diagScale * diagScale;
        return rawDeriv;
    }

public:
    BoundaryConnection() = default;

    BoundaryConnection(int numIn, int numOut, const std::vector<BoundaryBatch>& batches, const Matrix& diag, const Matrix& s, double gamma = 0.5) : numInputs(numIn), numOutputs(numOut), rbfGamma(gamma), inputDiagonal(diag), sShift(s)
    {
        constraintsPerOutput.resize(numOutputs);
        mInvPerOutput.resize(numOutputs);

        for (const auto& batch : batches)
        {
            int pts = batch.inputs.getColumns();
            for (int p = 0; p < pts; ++p)
            {
                std::vector<double> loc(numInputs);
                std::vector<double> normLoc(numInputs);
                for (int d = 0; d < numInputs; ++d)
                {
                    loc[d] = batch.inputs.getAt(d, p);
                    normLoc[d] = inputDiagonal.getAt(d, d) * loc[d] + sShift.getAt(d, 0);
                }
                constraintsPerOutput[batch.functionIndex].push_back({batch.functionIndex, batch.derivativeOrder, batch.derivativeAxis, loc, normLoc, batch.targets.getAt(0, p)});
            }
        }

        gammaPerOutput.resize(numOutputs, rbfGamma);

        for (int f = 0; f < numOutputs; ++f)
        {
            const auto& cList = constraintsPerOutput[f];
            int m = static_cast<int>(cList.size());
            if (m == 0) continue;

            double minDistSq = std::numeric_limits<double>::max();
            for (int i = 0; i < m; ++i)
            {
                for (int k = i + 1; k < m; ++k)
                {
                    double d2 = 0.0;
                    for (int d = 0; d < numInputs; ++d)
                    {
                        double diff = cList[i].normLocation[d] - cList[k].normLocation[d];
                        d2 += diff * diff;
                    }
                    if (d2 > 1e-14 && d2 < minDistSq) minDistSq = d2;
                }
            }

            double effGamma = rbfGamma;
            if (m > 1 && minDistSq < std::numeric_limits<double>::max())
            {
                effGamma = std::max(rbfGamma, 1.5 / minDistSq);
            }
            gammaPerOutput[f] = effGamma;

            std::vector<double> M(m * m, 0.0);
            for (int i = 0; i < m; ++i)
            {
                double diagScale = (cList[i].derivativeOrder > 0) ? inputDiagonal.getAt(cList[i].derivativeAxis, cList[i].derivativeAxis) : 1.0;
                for (int k = 0; k < m; k++)
                {
                    M[i * m + k] = evalSupportDerivative(cList[i].normLocation, cList[k], cList[i].derivativeOrder, cList[i].derivativeAxis, effGamma, diagScale);
                }
                M[i * m + i] += 1e-6;
            }
            mInvPerOutput[f] = InvertMatrix(Matrix(M, m, m));
        }
        
    }

    template <typename ForwardFn>
    Value applyWithNetwork(const std::vector<Value>& inputs, const Value& rawOutput, ForwardFn&& forwardNetwork) const
    {
        int N = tape[rawOutput.index.getIndex()].data.getColumns();
        Value constrainedOutput = CreateZeroMatrixLike(tape[rawOutput.index.getIndex()].data);

        for (int f = 0; f < numOutputs; ++f)
        {
            Value g_f = rawOutput.extract_row(f);
            const auto& cList = constraintsPerOutput[f];
            int m = static_cast<int>(cList.size());

            if (m == 0)
            {
                constrainedOutput = constrainedOutput + g_f.insert_row(numOutputs, f);
                continue;
            }

            std::vector<double> batchLocs(numInputs * m, 0.0);
            bool needOrder1 = false;
            std::vector<bool> needOrder2Axis(numInputs, false);

            for (int i = 0; i < m; ++i)
            {
                for (int d = 0; d < numInputs; ++d)
                {
                    batchLocs[d * m + i] = cList[i].location[d];
                }
                if (cList[i].derivativeOrder >= 1) needOrder1 = true;
                if (cList[i].derivativeOrder == 2) needOrder2Axis[cList[i].derivativeAxis] = true;
            }

            int batchStart = tape.size();
            Value xBoundaryBatch = registerParam(Matrix(std::move(batchLocs), numInputs, m));
            Value diagVal = registerParam(inputDiagonal);
            Value sVal = registerParam(sShift);
            Value netIn = diagVal.matmul(xBoundaryBatch) + sVal;

            Value netOut = forwardNetwork(netIn);
            Value g_f_b = netOut.extract_row(f);

            Value grad1;
            if (needOrder1)
            {
                backwardfull(g_f_b.index.getIndex(), batchStart - 1, true);
                grad1 = tape[xBoundaryBatch.index.getIndex()].gradient;
            }

            std::vector<Value> grad2PerAxis(numInputs);
            for (int ax = 0; ax < numInputs; ++ax)
            {
                if (needOrder2Axis[ax])
                {
                    Value d1_ax = extractPartial(grad1, ax);
                    backwardfull(d1_ax.index.getIndex(), batchStart - 1, true);
                    grad2PerAxis[ax] = tape[xBoundaryBatch.index.getIndex()].gradient;
                }
            }

            Value R = CreateZeroMatrixLike(Matrix(std::vector<double>(m, 0.0), m, 1));
            for (int i = 0; i < m; ++i)
            {
                Value rowVal = g_f_b;
                if (cList[i].derivativeOrder == 1)
                {
                    rowVal = extractPartial(grad1, cList[i].derivativeAxis);
                }
                else if (cList[i].derivativeOrder == 2)
                {
                    rowVal = extractPartial(grad2PerAxis[cList[i].derivativeAxis], cList[i].derivativeAxis);
                }

                std::vector<double> unitCol(m, 0.0);
                unitCol[i] = 1.0;
                Value pred_i = rowVal.matmul(registerParam(Matrix(std::move(unitCol), m, 1)));
                Value res_i = CreateConstant(cList[i].targetValue) - pred_i;
                R = R + res_i.insert_row(m, i);
            }
            Value eta = registerParam(mInvPerOutput[f]).matmul(R);

            std::vector<Value> normInputs(numInputs);
            for (int d = 0; d < numInputs; ++d)
            {
                double diag_d = inputDiagonal.getAt(d, d);
                double shift_d = sShift.getAt(d, 0);
                normInputs[d] = (inputs[d] * diag_d) - (-shift_d);
            }

            std::vector<Value> basisRows;
            basisRows.reserve(m);
            for (int k = 0; k < m; ++k)
            {
                basisRows.push_back(evalSupportBasis(normInputs, cList[k], gammaPerOutput[f]));
            }

            while (basisRows.size() > 1)
            {
                std::vector<Value> nextLevel;
                nextLevel.reserve((basisRows.size() + 1) / 2);
                for (size_t k = 0; k < basisRows.size(); k += 2)
                {
                    if (k + 1 < basisRows.size())
                    {
                        nextLevel.push_back(basisRows[k].concat_rows(basisRows[k + 1]));
                    }
                    else
                    {
                        nextLevel.push_back(basisRows[k]);
                    }
                }
                basisRows = std::move(nextLevel);
            }
            Value S = basisRows[0];

            Value u_f = g_f + eta.transpose().matmul(S);
            constrainedOutput = constrainedOutput + u_f.insert_row(numOutputs, f);
        }

        return constrainedOutput;
    }
};