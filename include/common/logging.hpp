#ifndef DX_LOCALIZATION_LOGGING_HPP
#define DX_LOCALIZATION_LOGGING_HPP

#ifndef SPDLOG_ACTIVE_LEVEL
#define SPDLOG_ACTIVE_LEVEL SPDLOG_LEVEL_TRACE
#endif

#include <spdlog/spdlog.h>
#include <spdlog/async.h>
#include <spdlog/sinks/rotating_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/sinks/stdout_sinks.h>
#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "common/config_server.hpp"

namespace dx_localization
{
  namespace logging
  {
    inline spdlog::level::level_enum parseLevel(const std::string& value)
    {
      std::string lower = value;
      std::transform(lower.begin(), lower.end(), lower.begin(),
                     [](const unsigned char c) { return static_cast<char>(std::tolower(c)); });
      if (lower == "trace")
      {
        return spdlog::level::trace;
      }
      if (lower == "debug")
      {
        return spdlog::level::debug;
      }
      if (lower == "info")
      {
        return spdlog::level::info;
      }
      if (lower == "warn" || lower == "warning")
      {
        return spdlog::level::warn;
      }
      if (lower == "error")
      {
        return spdlog::level::err;
      }
      if (lower == "critical")
      {
        return spdlog::level::critical;
      }
      if (lower == "off")
      {
        return spdlog::level::off;
      }
      return spdlog::level::info;
    }

    inline std::string makeRunLogPath(const std::string& configured)
    {
      const std::filesystem::path base(configured);
      std::string stem = base.stem().string();
      if (stem.empty())
      {
        stem = "dx_localization";
      }
      std::string extension = base.extension().string();
      if (extension.empty())
      {
        extension = ".log";
      }
      const auto now = std::chrono::system_clock::now();
      const std::time_t time = std::chrono::system_clock::to_time_t(now);
      std::tm tm{};
      if (localtime_r(&time, &tm) == nullptr)
      {
        gmtime_r(&time, &tm);
      }
      const auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()).count() % 1000;
      std::ostringstream name;
      name << stem << std::put_time(&tm, "%Y%m%d_%H%M%S") << extension;
      return (base.parent_path() / name.str()).string();
    }

    inline std::unordered_map<std::string, std::shared_ptr<spdlog::logger>>& registry()
    {
      static std::unordered_map<std::string, std::shared_ptr<spdlog::logger>> loggers;
      return loggers;
    }

    inline std::shared_ptr<spdlog::logger> fallbackLogger()
    {
      static const std::shared_ptr<spdlog::logger> logger = [] {
        auto sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
        auto result = std::make_shared<spdlog::logger>("dx.fallback", sink);
        result->set_level(spdlog::level::warn);
        result->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%l] [t=%t] [%n] %v");
        return result;
      }();
      return logger;
    }

    inline void initBootstrap()
    {
      spdlog::set_default_logger(fallbackLogger());
    }

    inline std::shared_ptr<spdlog::logger> get(const std::string& module)
    {
      const auto& loggers = registry();
      const auto it = loggers.find(module);
      if (it != loggers.end())
      {
        return it->second;
      }
      return fallbackLogger();
    }

    inline bool throttle(const std::string_view key, const int interval_ms)
    {
      static std::mutex mutex;
      static std::unordered_map<std::string, std::chrono::steady_clock::time_point> last;
      const auto now = std::chrono::steady_clock::now();
      std::lock_guard<std::mutex> lock(mutex);
      const std::string name(key);
      const auto it = last.find(name);
      if (it == last.end() || now - it->second >= std::chrono::milliseconds(interval_ms))
      {
        last[name] = now;
        return true;
      }
      return false;
    }

    inline void configure(const ConfigServer& config, const std::string& node_name)
    {
      if (!config.get<bool>("logging/enable", true))
      {
        for (const auto& entry : registry())
        {
          entry.second->set_level(spdlog::level::off);
        }
        fallbackLogger()->set_level(spdlog::level::off);
        return;
      }

      const std::string global_level = config.get<std::string>("logging/level", "info");
      const std::string pattern = config.get<std::string>(
        "logging/pattern", "[%Y-%m-%d %H:%M:%S.%e] [%l] [t=%t] [%n] %v");
      const std::string timezone = config.get<std::string>("logging/timezone", "");
      if (!timezone.empty())
      {
        setenv("TZ", timezone.c_str(), 1);
        tzset();
      }
      const bool console_enabled = config.get<bool>("logging/console/enable", true);
      const std::string console_level = config.get<std::string>("logging/console/level", global_level);
      const bool console_color = config.get<bool>("logging/console/color", true);
      const bool file_enabled = config.get<bool>("logging/file/enable", true);
      const std::string file_path = config.get<std::string>(
        "logging/file/path",
        "/home/wjr/rm/jelly_ws/src/rm_sentry/localization/dx_localization/log/dx_localization.log");
      const std::string file_level = config.get<std::string>("logging/file/level", global_level);
      const int max_size_mb = std::max(1, config.get<int>("logging/file/max_size_mb", 50));
      const int max_files = std::max(1, config.get<int>("logging/file/max_files", 5));
      const bool unique_per_run = config.get<bool>("logging/file/unique_per_run", true);
      const std::string actual_file_path = unique_per_run ? makeRunLogPath(file_path) : file_path;
      const bool async_enabled = config.get<bool>("logging/async/enable", true);
      const int queue_size = std::max(64, config.get<int>("logging/async/queue_size", 8192));
      const int thread_count = std::max(1, config.get<int>("logging/async/thread_count", 1));
      const int flush_interval_ms = std::max(100, config.get<int>("logging/async/flush_interval_ms", 1000));
      const std::string overflow = config.get<std::string>("logging/async/overflow", "overrun_oldest");

      std::vector<spdlog::sink_ptr> sinks;
      if (console_enabled)
      {
        spdlog::sink_ptr sink;
        if (console_color)
        {
          sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
        }
        else
        {
          sink = std::make_shared<spdlog::sinks::stderr_sink_mt>();
        }
        sink->set_level(parseLevel(console_level));
        sinks.push_back(sink);
      }

      if (file_enabled)
      {
        try
        {
          const std::filesystem::path path(actual_file_path);
          if (path.has_parent_path())
          {
            std::filesystem::create_directories(path.parent_path());
          }
          auto sink = std::make_shared<spdlog::sinks::rotating_file_sink_mt>(
            actual_file_path, static_cast<std::size_t>(max_size_mb) * 1024 * 1024,
            static_cast<std::size_t>(max_files));
          sink->set_level(parseLevel(file_level));
          sinks.push_back(sink);
        }
        catch (const std::exception& ex)
        {
          std::fprintf(stderr, "dx logging file sink failed path=%s: %s\n", actual_file_path.c_str(), ex.what());
        }
      }

      if (sinks.empty())
      {
        auto sink = std::make_shared<spdlog::sinks::stderr_sink_mt>();
        sink->set_level(parseLevel(global_level));
        sinks.push_back(sink);
      }

      const auto overflow_policy = overflow == "block"
                                     ? spdlog::async_overflow_policy::block
                                     : spdlog::async_overflow_policy::overrun_oldest;
      if (async_enabled)
      {
        if (!spdlog::thread_pool())
        {
          spdlog::init_thread_pool(static_cast<std::size_t>(queue_size),
                                   static_cast<std::size_t>(thread_count));
        }
      }

      const std::vector<std::string> modules = {
        "nodelet", "init", "frontend", "manager", "state",
        "registration", "relocalization", "graph", "keyframe", "publish"
      };

      for (const auto& entry : registry())
      {
        const std::string full_name = "dx." + entry.first;
        if (spdlog::get(full_name))
        {
          spdlog::drop(full_name);
        }
      }
      registry().clear();

      for (const auto& module : modules)
      {
        const std::string full_name = "dx." + module;
        const std::string module_level = config.get<std::string>("logging/modules/" + module, global_level);
        std::shared_ptr<spdlog::logger> logger;
        if (async_enabled)
        {
          logger = std::make_shared<spdlog::async_logger>(
            full_name, sinks.begin(), sinks.end(), spdlog::thread_pool(), overflow_policy);
        }
        else
        {
          logger = std::make_shared<spdlog::logger>(full_name, sinks.begin(), sinks.end());
        }
        logger->set_level(parseLevel(module_level));
        logger->set_pattern(pattern);
        logger->flush_on(spdlog::level::warn);
        if (spdlog::get(full_name))
        {
          spdlog::drop(full_name);
        }
        spdlog::register_logger(logger);
        registry()[module] = logger;
      }

      if (spdlog::get("dx"))
      {
        spdlog::drop("dx");
      }
      auto root = std::make_shared<spdlog::logger>("dx", sinks.begin(), sinks.end());
      root->set_level(parseLevel(global_level));
      root->set_pattern(pattern);
      root->flush_on(spdlog::level::warn);
      spdlog::set_default_logger(root);
      root->info("logging configured node={} level={} console={} file={} async={} path={}",
                 node_name, global_level, console_enabled, file_enabled, async_enabled, actual_file_path);

      spdlog::flush_every(std::chrono::seconds(std::max(1, flush_interval_ms / 1000)));
      spdlog::set_error_handler([](const std::string& message) {
        std::fprintf(stderr, "dx spdlog error: %s\n", message.c_str());
      });
    }

    inline void flush()
    {
      for (const auto& entry : registry())
      {
        if (entry.second)
        {
          entry.second->flush();
        }
      }
      if (const auto root = spdlog::default_logger())
      {
        root->flush();
      }
    }

    inline void shutdown()
    {
      flush();
      spdlog::shutdown();
      registry().clear();
    }
  }
}

#define DX_LOG_TRACE(module, ...) \
  do { auto dx_logger__ = ::dx_localization::logging::get(module); SPDLOG_LOGGER_TRACE(dx_logger__, __VA_ARGS__); } while (0)

#define DX_LOG_DEBUG(module, ...) \
  do { auto dx_logger__ = ::dx_localization::logging::get(module); SPDLOG_LOGGER_DEBUG(dx_logger__, __VA_ARGS__); } while (0)

#define DX_LOG_INFO(module, ...) \
  do { auto dx_logger__ = ::dx_localization::logging::get(module); SPDLOG_LOGGER_INFO(dx_logger__, __VA_ARGS__); } while (0)

#define DX_LOG_WARN(module, ...) \
  do { auto dx_logger__ = ::dx_localization::logging::get(module); SPDLOG_LOGGER_WARN(dx_logger__, __VA_ARGS__); } while (0)

#define DX_LOG_ERROR(module, ...) \
  do { auto dx_logger__ = ::dx_localization::logging::get(module); SPDLOG_LOGGER_ERROR(dx_logger__, __VA_ARGS__); } while (0)

#define DX_LOG_THROTTLE(module, level, interval_ms, key, ...) \
  do { \
    auto dx_logger__ = ::dx_localization::logging::get(module); \
    if (dx_logger__->should_log(level) && ::dx_localization::logging::throttle(key, interval_ms)) { \
      dx_logger__->log(level, __VA_ARGS__); \
    } \
  } while (0)

#endif
