#pragma once

#include <duckdb.hpp>

namespace duckdb {

// Standard 'train' function interface for classification receiving 'feature, labels, params, model' and
// returning (integer) classifications along with model (as JSON string) in model table
unique_ptr<FunctionData> MlpackTrainTableBindInt(ClientContext &context, TableFunctionBindInput &input,
                                                 vector<LogicalType> &return_types, vector<Identifier> &names);

// Standard 'train' function interface for unsupervides classification receiving 'feature, params, model'
// and returning (integer) classifications along with model (as JSON string) in model table
unique_ptr<FunctionData> MlpackUnsupervisedTrainTableBindInt(ClientContext &context, TableFunctionBindInput &input,
                                                             vector<LogicalType> &return_types,
                                                             vector<Identifier> &names);

// Standard 'predict' function receiving 'features, model' and returning integer classifications
unique_ptr<FunctionData> MlpackPredictTableBindInt(ClientContext &context, TableFunctionBindInput &input,
                                                   vector<LogicalType> &return_types, vector<Identifier> &names);

// Standard 'probabilities' (or fitted values) function receiving 'features, model' and returning
unique_ptr<FunctionData> MlpackTrainTableBindDouble(ClientContext &context, TableFunctionBindInput &input,
                                                    vector<LogicalType> &return_types, vector<Identifier> &names);

// Standard 'train' function interface for regression receiving 'feature, labels, params, model' and
// returning (double) fitted values along with model (as JSON string) in model table
unique_ptr<FunctionData> MlpackPredictTableBindDouble(ClientContext &context, TableFunctionBindInput &input,
                                                      vector<LogicalType> &return_types, vector<Identifier> &names);

// Binding 'train' function interface for regression receiving 'feature, labels, params' and
// returning model as JSON string in two-column (previous format, '<key, json>') model table
unique_ptr<FunctionData> MlpackBindingTrainTableBindVarchar(ClientContext &context, TableFunctionBindInput &input,
                                                            vector<LogicalType> &return_types,
                                                            vector<Identifier> &names);
// Binding 'predict' function receiving 'features, model' and returning integer classifications
unique_ptr<FunctionData> MlpackBindingPredictTableBindInt(ClientContext &context, TableFunctionBindInput &input,
                                                          vector<LogicalType> &return_types, vector<Identifier> &names);
// Binding 'predict' function receiving 'model, features, parameters' and returning double probabilities (or fits)
unique_ptr<FunctionData> MlpackBindingPredictTableBindDouble(ClientContext &context, TableFunctionBindInput &input,
                                                             vector<LogicalType> &return_types,
                                                             vector<Identifier> &names);

void MlpackMlpackVersion(DataChunk &args, ExpressionState &state, Vector &result);
void MlpackArmadilloVersion(DataChunk &args, ExpressionState &state, Vector &result);

} // namespace duckdb
