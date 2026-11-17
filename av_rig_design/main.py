"""Original Fire command names backed by canonical simulation modules."""

from pathlib import Path
import sys

from fire import Fire


# Direct script execution starts with av_rig_design on sys.path, not its parent.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    """Dispatch the original capture, calibration, and visualization commands."""
    from av_rig_design.simulation import carla, calibration, visualization

    Fire({
        'scrape': carla.scrape,
        'scrape_calib': calibration.scrape_calib,
        'check_parsing': calibration.check_parsing,
        'scrape_ncars': calibration.scrape_ncars,
        'plot_ncardist': calibration.plot_ncardist,
        'visualize': visualization.visualize,
        'copy_map_data': visualization.copy_map_data,
        'find_lyft_run': visualization.find_lyft_run,
    })


if __name__ == '__main__':
    main()
