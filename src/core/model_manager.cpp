#include "core/model_manager.hpp"
#include "core/logger.hpp"
#include <stdexcept>

void ModelManager::loadModel(const std::string& filepath)
{
    
    if(model)
    {
        SYNAPSE_LOG("[SYSTEM] Destroying previous model...");
        model.reset();
    }

    SYNAPSE_LOG("[SYSTEM] Loading model from: " << filepath);

    
    auto layers = ModelFactory::buildnetwork(filepath);
    model = std::make_unique<Model>(std::move(layers));

    SYNAPSE_LOG("[SYSTEM] Model loaded successfully. (" << model->getLayerCount() << " layers)");
}

void ModelManager::destroyModel()
{
    if(model)
    {
        model.reset();
        SYNAPSE_LOG("[SYSTEM] Model destroyed.");
    }
    else
    {
        SYNAPSE_LOG("[SYSTEM] No model loaded.");
    }
}

Model& ModelManager::getModel()
{
    if(!model)
    {
        throw std::runtime_error("No model is currently loaded. Use 'load' first.");
    }
    return *model;
}

bool ModelManager::hasModel() const
{
    return model != nullptr;
}
