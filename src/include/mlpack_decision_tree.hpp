
#pragma once

#include <duckdb.hpp>
#include <mlpack.hpp>
#include <duckdb_utilities.hpp>
#include <mlpack_model_data.hpp>

namespace duckdb {

void MlpackDecisionTreeTrainTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);

void MlpackDecisionTreePredictTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);

// Binding variants
void MlpackBindingDecisionTreeTrainTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);
void MlpackBindingDecisionTreeClassifyTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);
void MlpackBindingDecisionTreeProbabilitiesTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);

} // namespace duckdb
