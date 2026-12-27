#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>

namespace sonder::inference {

// In-memory identity parameters owned by the broker, never supplied by a request.
// This check runs inside the confined worker after driver admission but before a
// logical device is opened. It does not grant permission to load a driver.
struct VulkanIgpuPin {
    using DeviceUuid = std::array<std::uint8_t, 16>;
    using PciBdf = std::array<std::uint32_t, 4>;  // domain, bus, device, function

    struct Observed {
        std::uint32_t vendor_id = 0;
        std::uint32_t device_id = 0;
        bool integrated = false;
        DeviceUuid uuid{};
        std::optional<PciBdf> bdf;
    };

    std::uint32_t device_id = 0;
    DeviceUuid uuid{};
    std::optional<PciBdf> bdf;

    [[nodiscard]] constexpr bool matches_isolated_set(
        std::span<const Observed> devices) const noexcept {
        if (devices.size() != 1 || device_id == 0 || uuid == DeviceUuid{}) return false;
        const auto& observed = devices.front();
        return observed.vendor_id == 0x1002u && observed.device_id == device_id &&
               observed.integrated && observed.uuid == uuid &&
               (!bdf || observed.bdf == bdf);
    }
};

}  // namespace sonder::inference
