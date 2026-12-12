import ctypes as c
import os
import subprocess
import sys
from uuid import UUID

U32, Ptr = c.c_uint32, c.c_void_p


class ApplicationInfo(c.Structure):
    _fields_ = [
        ("kind", U32), ("next", Ptr), ("name", c.c_char_p),
        ("version", U32), ("engine", c.c_char_p), ("engine_version", U32),
        ("api_version", U32),
    ]


class InstanceInfo(c.Structure):
    _fields_ = [
        ("kind", U32), ("next", Ptr), ("flags", U32),
        ("app", c.POINTER(ApplicationInfo)),
        ("layer_count", U32), ("layers", Ptr),
        ("extension_count", U32), ("extensions", Ptr),
    ]


class DeviceID(c.Structure):
    _fields_ = [
        ("kind", U32), ("next", Ptr), ("uuid", c.c_ubyte * 16),
        ("driver_uuid", c.c_ubyte * 16), ("luid", c.c_ubyte * 8),
        ("node_mask", U32), ("luid_valid", U32),
    ]


class DeviceProperties(c.Structure):
    _fields_ = [
        ("kind", U32), ("next", Ptr), ("properties", c.c_uint64 * 512),
    ]


def visible_uuids():
    vk = c.CDLL("libvulkan.so.1")
    vk.vkCreateInstance.argtypes = [c.POINTER(InstanceInfo), Ptr, c.POINTER(Ptr)]
    vk.vkEnumeratePhysicalDevices.argtypes = [Ptr, c.POINTER(U32), c.POINTER(Ptr)]
    vk.vkGetPhysicalDeviceProperties2.argtypes = [Ptr, c.POINTER(DeviceProperties)]
    vk.vkGetPhysicalDeviceProperties2.restype = None
    vk.vkDestroyInstance.argtypes = [Ptr, Ptr]
    vk.vkDestroyInstance.restype = None

    # Vulkan 1.1 exposes device UUIDs without creating a logical GPU device.
    app = ApplicationInfo(0, None, b"ec518-gpu-check", 0, None, 0, (1 << 22) | (1 << 12))
    info = InstanceInfo(1, None, 0, c.pointer(app), 0, None, 0, None)
    instance = Ptr()
    status = vk.vkCreateInstance(c.byref(info), None, c.byref(instance))
    if status:
        raise RuntimeError(f"vkCreateInstance failed: {status}")

    try:
        count = U32()
        status = vk.vkEnumeratePhysicalDevices(instance, c.byref(count), None)
        if status or not count.value:
            raise RuntimeError(f"Vulkan device enumeration failed: {status}")
        devices = (Ptr * count.value)()
        status = vk.vkEnumeratePhysicalDevices(instance, c.byref(count), devices)
        if status:
            raise RuntimeError(f"Vulkan device listing failed: {status}")

        for device in devices[:count.value]:
            identity = DeviceID(1000071004)
            props = DeviceProperties(1000059001, c.addressof(identity))
            vk.vkGetPhysicalDeviceProperties2(device, c.byref(props))
            print(UUID(bytes=bytes(identity.uuid)))
    finally:
        vk.vkDestroyInstance(instance, None)


if sys.argv[1] == "--list":
    visible_uuids()
else:
    expected, pci_filter = sys.argv[1:]
    for candidate in (pci_filter, "1", "2", "3", "0"):
        env = {**os.environ, "DRI_PRIME": candidate}
        result = subprocess.run(
            [sys.executable, __file__, "--list"],
            env=env, capture_output=True, text=True, timeout=15,
        )
        found = result.stdout.strip().lower().splitlines()
        print(f"Vulkan probe DRI_PRIME={candidate}: {found}", file=sys.stderr)
        if result.returncode == 0 and found == [expected.lower()]:
            print(candidate)
            break
        if result.returncode:
            print(result.stderr.strip(), file=sys.stderr)
    else:
        raise SystemExit("No Vulkan selector exposed only the SCC-assigned GPU.")
