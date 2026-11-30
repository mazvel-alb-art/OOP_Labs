#ifndef IREGRESSOR_HPP
#define IREGRESSOR_HPP

#include <ml/models/i_model.hpp>

/**
 * @brief Общий контракт регрессоров.
 *
 * Дополнительных методов сейчас не требует — просто наследник IModel.
 */
class IRegressor : public IModel {
  public:
    virtual ~IRegressor() = default;
};

#endif