
#pragma once

#include <duckdb.hpp>
#include <mlpack.hpp>
#include <duckdb_utilities.hpp>
#include <mlpack_model_data.hpp>

namespace duckdb {

void MlpackAdaboostTrainTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);

void MlpackAdaboostPredictTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);

// Binding variants
void MlpackBindingAdaboostTrainTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);
void MlpackBindingAdaboostClassifyTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);
void MlpackBindingAdaboostProbabilitiesTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);

} // namespace duckdb
