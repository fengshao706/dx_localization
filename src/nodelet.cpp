//
// Created by wjr on 2026/11/22.
//

#include <nodelet/nodelet.h>
#include <pluginlib/class_list_macros.hpp>
#include <memory>
#include "../include/common/config_server.hpp"
#include "../include/common/state_machine.hpp"
#include "initialize.hpp"
#include "../include/common/types.hpp"
#include "../include/graph/regis_factor.hpp"
#include "../include/graph/graph_manager.hpp"
#include "../include/graph/scancontext_factor.hpp"
#include "localization_manager.hpp"
#include "key_frame_map.hpp"

namespace dx_localization
{
  class Localization : public nodelet::Nodelet
  {
  public:
    Localization() = default;

    void onInit() override
    {
      const std::string config_file = getPrivateNodeHandle().param<std::string>("config_file", "");
      if (!config_file.empty())
      {
        config_server_.load(config_file);
      }

      localization_manager_ = std::make_unique<LocalizationManager>(getPrivateNodeHandle(), config_server_);
    }

    LocalizationSnapshot localization_snapshot;

  private:
    ConfigServer config_server_;
    std::unique_ptr<LocalizationManager> localization_manager_;
  };
}

PLUGINLIB_EXPORT_CLASS(dx_localization::Localization, nodelet::Nodelet)

