
#pragma once

#include <duckdb.hpp>
#include <mlpack.hpp>
#include <duckdb_utilities.hpp>
#include <mlpack_model_data.hpp>

namespace duckdb {

void MlpackRandomForestTrainTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);

void MlpackRandomForestPredictTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);

void MlpackRandomForestProbabilityTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);

// Binding variants
void MlpackBindingRandomForestTrainTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);
void MlpackBindingRandomForestClassifyTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);
void MlpackBindingRandomForestProbabilitiesTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);

} // namespace duckdb
