"""To-scale schematic of a core design: cross-section, axial section and a unit-cell close-up.

Everything is drawn from the :class:`~reactorcore.model.design.CoreDesign` to scale, apart from
the radial thickness of the drum absorber layer (not a design input; drawn as 20 % of the drum
radius). Channels are drawn at their real lattice positions, so the picture shows how many there
are and how they sit in the core.

Requires matplotlib (the ``plot`` extra). Physics code never imports this module.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from reactorcore.geometry import CoreGeometry, RingPartition
from reactorcore.model.design import CoreDesign
from reactorcore.model.settings import SolverSettings
from reactorcore.model.shapes import Rectangular, Round, Square

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

__all__ = ["CoreSchematic", "HexChannelLayout"]

FloatArray = npt.NDArray[np.float64]

# Colours: one per material role, used in both views and the legend.
COLOURS = {
    "fuel": "#d9a35f",
    "coating": "#5b5b5b",
    "channel": "#ffffff",
    "reflector": "#9fc5e8",
    "drum": "#7fb0d8",
    "absorber": "#262626",
    "rod": "#262626",
    "plenum": "#eef5fb",
}
ABSORBER_THICKNESS_FRACTION = 0.2


class HexChannelLayout:
    """Channel centres on a square or hexagonal lattice, clipped to the channelled region.

    Parameters
    ----------
    pitch : float
        Centre-to-centre distance [m].
    lattice : {"hex", "square"}
    """

    def __init__(self, pitch: float, lattice: str = "hex") -> None:
        self.pitch = pitch
        self.lattice = lattice

    def _grid(self, half_width: float, half_height: float) -> FloatArray:
        p = self.pitch
        dy = p * math.sqrt(3.0) / 2.0 if self.lattice == "hex" else p
        n_rows = int(half_height / dy) + 1
        n_cols = int(half_width / p) + 2
        points = []
        for j in range(-n_rows, n_rows + 1):
            shift = 0.5 * p if (self.lattice == "hex" and j % 2) else 0.0
            x = np.arange(-n_cols, n_cols + 1) * p + shift
            points.append(np.column_stack([x, np.full(x.size, j * dy)]))
        return np.vstack(points)

    def points_in(
        self, shape: Round | Square | Rectangular, border: float, d_channel: float
    ) -> FloatArray:
        """Centres [m] of every channel that fits wholly inside the shape minus its border."""
        r = d_channel / 2.0
        if isinstance(shape, Round):
            R = shape.D / 2.0 - border
            xy = self._grid(R, R)
            return xy[np.hypot(xy[:, 0], xy[:, 1]) + r <= R + 1e-12]
        W, H = (shape.side, shape.side) if isinstance(shape, Square) else (shape.W, shape.H)
        hw, hh = W / 2.0 - border, H / 2.0 - border
        xy = self._grid(hw, hh)
        return xy[(np.abs(xy[:, 0]) + r <= hw + 1e-12) & (np.abs(xy[:, 1]) + r <= hh + 1e-12)]


class CoreSchematic:
    """Draws the design.

    Parameters
    ----------
    design : CoreDesign
    settings : SolverSettings, optional
        Used for the thermal-hydraulic ring boundaries.
    """

    def __init__(self, design: CoreDesign, settings: SolverSettings | None = None) -> None:
        self.design = design
        self.settings = settings or SolverSettings()
        self.geometry = CoreGeometry(
            design.shape,
            design.channels,
            design.L_active,
            design.fuel.coating_thickness,
            design.channels.border_width,
        )
        self.channels = HexChannelLayout(design.channels.pitch, design.channels.lattice).points_in(
            design.shape, design.channels.border_width, design.channels.d_channel
        )

    # --- geometry helpers -----------------------------------------------------------------
    @property
    def R_core(self) -> float:
        return self.design.R_core_equivalent

    @property
    def R_outer(self) -> float:
        return self.R_core + self.design.radial_reflector.thickness

    def drum_absorber_directions(self) -> list[tuple[FloatArray, FloatArray]]:
        """(centre [m], unit vector to the middle of the absorber arc) for each drum.

        θ = 0 points the absorber at the core axis; θ rotates it away, up to 180° (facing out).
        """
        drums = self.design.drums
        if drums is None:
            return []
        Rc = self.design.drum_center_radius
        out = []
        for i in range(drums.n):
            phi = 2.0 * math.pi * i / drums.n
            centre = Rc * np.array([math.cos(phi), math.sin(phi)])
            inward = phi + math.pi
            facing = inward + math.radians(drums.theta_deg)
            out.append((centre, np.array([math.cos(facing), math.sin(facing)])))
        return out

    # --- drawing --------------------------------------------------------------------------
    def figure(self) -> Figure:
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(20, 8.5), layout="constrained")
        grid = fig.add_gridspec(2, 3, width_ratios=[1.0, 0.42, 1.0], height_ratios=[1.0, 1.0])
        ax_xy = fig.add_subplot(grid[:, 0])
        ax_cell = fig.add_subplot(grid[0, 1])
        ax_text = fig.add_subplot(grid[1, 1])
        ax_rz = fig.add_subplot(grid[:, 2])
        self.draw_cross_section(ax_xy)
        self.draw_axial_section(ax_rz)
        self.draw_unit_cell(ax_cell)
        self.draw_key_dimensions(ax_text)
        self._legend(fig)
        n_ch = self.channels.shape[0]
        fig.suptitle(
            f"Core schematic (to scale): {n_ch} channels, d = {self.design.channels.d_channel * 1e3:.2f} mm, "
            f"pitch = {self.design.channels.pitch * 1e3:.2f} mm, "
            f"void fraction {self.geometry.core_void_fraction:.3f}",
            fontsize=13,
        )
        return fig

    def save(self, path: str | Path, dpi: int = 200) -> Path:
        import matplotlib.pyplot as plt

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig = self.figure()
        fig.savefig(out, dpi=dpi)
        plt.close(fig)
        return out

    def _channel_collection(self, ax: Axes, xy: FloatArray, diameter: float, colour: str) -> None:
        from matplotlib.collections import EllipseCollection

        n = xy.shape[0]
        ax.add_collection(
            EllipseCollection(
                np.full(n, diameter),
                np.full(n, diameter),
                np.zeros(n),
                units="xy",
                offsets=xy,
                offset_transform=ax.transData,
                facecolors=colour,
                edgecolors="none",
            )
        )

    def _core_outline(self, ax: Axes, colour: str, inset: float = 0.0, **kw: Any) -> None:
        from matplotlib.patches import Circle, Rectangle

        s = self.design.shape
        if isinstance(s, Round):
            ax.add_patch(Circle((0, 0), s.D / 2 - inset, facecolor=colour, **kw))
        else:
            W, H = (s.side, s.side) if isinstance(s, Square) else (s.W, s.H)
            ax.add_patch(
                Rectangle(
                    (-W / 2 + inset, -H / 2 + inset),
                    W - 2 * inset,
                    H - 2 * inset,
                    facecolor=colour,
                    **kw,
                )
            )

    def draw_cross_section(self, ax: Axes) -> None:
        from matplotlib.patches import Circle, Wedge

        d = self.design
        ax.add_patch(
            Circle((0, 0), self.R_outer, facecolor=COLOURS["reflector"], edgecolor="k", lw=0.8)
        )
        self._core_outline(ax, COLOURS["fuel"], edgecolor="k", lw=0.8)
        self._channel_collection(ax, self.channels, d.channels.d_channel, COLOURS["channel"])

        rings = RingPartition.equal_area(self.geometry.R_channelled, self.settings.n_rings)
        for r in rings.r_edges[1:]:
            ax.add_patch(Circle((0, 0), r, fill=False, ls="--", lw=0.8, ec="#1f4e79"))
        ax.text(
            0,
            rings.r_edges[1] * 0.5,
            "TH ring 1",
            ha="center",
            va="center",
            fontsize=8,
            color="#1f4e79",
        )

        if d.drums is not None:
            r_d = d.drums.radius
            half_arc = d.drums.absorber_arc_deg / 2.0
            for centre, facing in self.drum_absorber_directions():
                ax.add_patch(
                    Circle(tuple(centre), r_d, facecolor=COLOURS["drum"], edgecolor="k", lw=0.6)
                )
                mid = math.degrees(math.atan2(facing[1], facing[0]))
                ax.add_patch(
                    Wedge(
                        tuple(centre),
                        r_d,
                        mid - half_arc,
                        mid + half_arc,
                        width=ABSORBER_THICKNESS_FRACTION * r_d,
                        facecolor=COLOURS["absorber"],
                    )
                )
        if d.rods is not None:
            for i in range(d.rods.count):
                phi = 2 * math.pi * i / d.rods.count
                c = (d.rods.ring_radius * math.cos(phi), d.rods.ring_radius * math.sin(phi))
                ax.add_patch(Circle(c, d.rods.radius, facecolor=COLOURS["rod"]))

        self._frame(ax, "Cross-section (mid-plane), air flows out of the page")

    def draw_axial_section(self, ax: Axes) -> None:
        from matplotlib.patches import FancyArrow, Rectangle

        d = self.design
        R, Ro = self.R_core, self.R_outer
        L = d.L_active
        t_in, t_out = d.axial_reflector.thickness_inlet, d.axial_reflector.thickness_outlet
        L_in, L_out = d.axial_reflector.L_unfuelled_inlet, d.axial_reflector.L_unfuelled_outlet
        z_bot, z_top = -t_in, L + t_out
        H = z_top - z_bot
        plenum = 0.18 * H

        ax.add_patch(
            Rectangle(
                (-Ro, z_bot), 2 * Ro, H, facecolor=COLOURS["reflector"], edgecolor="k", lw=0.8
            )
        )
        ax.add_patch(Rectangle((-R, 0), 2 * R, L, facecolor=COLOURS["fuel"], edgecolor="k", lw=0.8))
        for z0, h in ((z_bot, t_in), (L, t_out)):
            ax.add_patch(
                Rectangle(
                    (-R, z0),
                    2 * R,
                    h,
                    facecolor=COLOURS["reflector"],
                    edgecolor="k",
                    lw=0.8,
                    hatch="...",
                )
            )

        # channels in the section plane y = 0 (the lattice row through the axis)
        row = self.channels[np.abs(self.channels[:, 1]) < 1e-9, 0]
        dch = d.channels.d_channel
        for x in row:
            ax.add_patch(
                Rectangle(
                    (x - dch / 2, -L_in),
                    dch,
                    L_in + L + L_out,
                    facecolor=COLOURS["channel"],
                    edgecolor="none",
                )
            )

        if d.drums is not None:
            Rc, r_d = d.drum_center_radius, d.drums.radius
            for sign in (-1, 1):
                ax.add_patch(
                    Rectangle(
                        (sign * Rc - r_d, z_bot), 2 * r_d, H, fill=False, ls=":", lw=0.9, ec="k"
                    )
                )
            ax.text(Rc, z_top + 0.01, "drum", ha="center", va="bottom", fontsize=8)

        for z0, label in ((z_bot - plenum, "inlet plenum"), (z_top, "exit plenum")):
            ax.add_patch(
                Rectangle(
                    (-Ro, z0),
                    2 * Ro,
                    plenum,
                    facecolor=COLOURS["plenum"],
                    edgecolor="#9db8cf",
                    lw=0.8,
                    ls="--",
                )
            )
            ax.text(-Ro * 0.95, z0 + plenum * 0.85, label, fontsize=9, va="top", color="#456")
        for x in np.linspace(-0.7 * R, 0.7 * R, 5):
            ax.add_patch(
                FancyArrow(x, z_bot - 0.85 * plenum, 0, 0.55 * plenum, width=0.004, color="#1f77b4")
            )
            ax.add_patch(
                FancyArrow(x, z_top + 0.2 * plenum, 0, 0.55 * plenum, width=0.004, color="#d62728")
            )
        ax.text(0, z_bot - 0.95 * plenum, "cold air in", ha="center", va="top", color="#1f77b4")
        ax.text(0, z_top + 0.97 * plenum, "hot air out", ha="center", va="bottom", color="#d62728")

        def dim(x: float, z0: float, z1: float, text: str) -> None:
            ax.annotate("", xy=(x, z0), xytext=(x, z1), arrowprops={"arrowstyle": "<->", "lw": 0.8})
            ax.text(x + 0.008, (z0 + z1) / 2, text, va="center", fontsize=9)

        dim(Ro + 0.02, 0, L, f"L active\n{L * 1e3:.0f} mm")
        dim(Ro + 0.02, z_bot, 0, f"{t_in * 1e3:.0f} mm")
        dim(Ro + 0.02, L, z_top, f"{t_out * 1e3:.0f} mm")
        ax.text(
            0,
            L / 2,
            "fuel + cooling channels",
            ha="center",
            va="center",
            fontsize=10,
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
        )
        ax.text(
            0,
            -t_in / 2,
            "axial reflector",
            ha="center",
            va="center",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
        )
        ax.text(
            0,
            L + t_out / 2,
            "axial reflector",
            ha="center",
            va="center",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
        )
        ax.text(
            -(R + Ro) / 2,
            L / 2,
            "radial reflector",
            rotation=90,
            ha="center",
            va="center",
            fontsize=9,
        )
        self._frame(ax, "Axial section (through the axis), flow upwards")
        ax.set_xlim(-Ro * 1.1, Ro * 1.45)
        ax.set_ylim(z_bot - plenum * 1.15, z_top + plenum * 1.15)

    def draw_unit_cell(self, ax: Axes) -> None:
        from matplotlib.patches import Circle, RegularPolygon

        d, cell = self.design, self.geometry.cell
        p = d.channels.pitch
        window = 1.6 * p
        near = self.channels[
            (np.abs(self.channels[:, 0]) < window + p) & (np.abs(self.channels[:, 1]) < window + p)
        ]
        ax.add_patch(_square(window, COLOURS["fuel"]))
        if d.fuel.coating_thickness > 0:
            self._channel_collection(ax, near, 2 * cell.r_fuel_inner, COLOURS["coating"])
        self._channel_collection(ax, near, d.channels.d_channel, COLOURS["channel"])
        if d.channels.lattice == "hex":
            ax.add_patch(
                RegularPolygon(
                    (0, 0),
                    6,
                    radius=p / math.sqrt(3.0),
                    orientation=0.0,
                    fill=False,
                    ls="--",
                    lw=0.8,
                    ec="#1f4e79",
                )
            )
        ax.add_patch(Circle((0, 0), cell.r_outer, fill=False, ls=":", lw=0.8, ec="k"))
        ax.annotate(
            "", xy=(0, -p * 0.0), xytext=(p, 0), arrowprops={"arrowstyle": "<->", "lw": 0.7}
        )
        ax.text(p / 2, p * 0.08, f"p = {p * 1e3:.2f}", ha="center", fontsize=9)
        ax.text(
            0,
            -d.channels.d_channel * 0.85,
            f"d = {d.channels.d_channel * 1e3:.2f}",
            ha="center",
            fontsize=9,
        )
        web = p - d.channels.d_channel - 2 * d.fuel.coating_thickness
        ax.set_title(
            f"Unit cell (mm): web {web * 1e3:.2f}, coating {d.fuel.coating_thickness * 1e6:.0f} µm\n"
            "dashed: lattice cell, dotted: equivalent annulus",
            fontsize=10,
        )
        ax.set_xlim(-window, window)
        ax.set_ylim(-window, window)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    def draw_key_dimensions(self, ax: Axes) -> None:
        """A text panel with the main dimensions."""
        d, g = self.design, self.geometry
        lines = [
            f"core diameter        {2 * self.R_core * 1e3:7.0f} mm",
            f"active length        {d.L_active * 1e3:7.0f} mm",
            f"radial reflector     {d.radial_reflector.thickness * 1e3:7.0f} mm  (OD {2 * self.R_outer * 1e3:.0f} mm)",
            f"axial reflectors     {d.axial_reflector.thickness_inlet * 1e3:4.0f} / {d.axial_reflector.thickness_outlet * 1e3:.0f} mm",
            f"channels             {self.channels.shape[0]:7d}  (model: {g.n_channels:.0f})",
            f"channel d / pitch    {d.channels.d_channel * 1e3:5.2f} / {d.channels.pitch * 1e3:.2f} mm",
            f"flow area            {g.flow_area * 1e4:7.1f} cm²",
            f"core void fraction   {g.core_void_fraction:7.3f}",
        ]
        if d.drums is not None:
            lines.append(
                f"drums                {d.drums.n:7d} x r {d.drums.radius * 1e3:.0f} mm, θ = {d.drums.theta_deg:.0f}°"
            )
        ax.text(
            0.0,
            1.0,
            "\n".join(lines),
            va="top",
            ha="left",
            family="monospace",
            fontsize=9.5,
            transform=ax.transAxes,
        )
        ax.set_title("Key dimensions", fontsize=11)
        ax.axis("off")

    @staticmethod
    def _frame(ax: Axes, title: str) -> None:
        ax.set_aspect("equal")
        ax.autoscale_view()
        ax.set_title(title)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]" if title.startswith("Cross") else "z [m]")
        ax.grid(alpha=0.2)

    def _legend(self, fig: Figure) -> None:
        from matplotlib.patches import Patch

        d = self.design
        items = [
            Patch(
                facecolor=COLOURS["fuel"], edgecolor="k", label=f"fuel matrix ({d.fuel.material})"
            ),
            Patch(facecolor=COLOURS["channel"], edgecolor="k", label="cooling channel"),
            Patch(
                facecolor=COLOURS["reflector"],
                edgecolor="k",
                label=f"reflector ({d.radial_reflector.material})",
            ),
        ]
        if d.fuel.coating_material:
            items.append(
                Patch(facecolor=COLOURS["coating"], label=f"coating ({d.fuel.coating_material})")
            )
        if d.drums is not None:
            items += [
                Patch(facecolor=COLOURS["drum"], edgecolor="k", label="control drum"),
                Patch(
                    facecolor=COLOURS["absorber"],
                    label=f"absorber ({d.drums.absorber_material}, thickness not to scale)",
                ),
            ]
        items.append(Patch(fill=False, ls="--", ec="#1f4e79", label="thermal-hydraulic rings"))
        fig.legend(
            handles=items, loc="outside lower center", ncol=len(items), fontsize=9, frameon=False
        )


def _square(half: float, colour: str) -> Patch:
    """A square background patch of half-width ``half`` [m]."""
    from matplotlib.patches import Rectangle

    return Rectangle((-half, -half), 2 * half, 2 * half, facecolor=colour, edgecolor="none")
