#include "core/inference_engine.hpp"
#include "core/logger.hpp"

Tensor InferenceEngine::run(const Model& model, const Tensor& input) const
{
    SYNAPSE_LOG("[SYSTEM] Running forward pass...");
    Tensor output = model.forward(input);
    return output;
}
