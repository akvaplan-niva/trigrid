"""
Represents triangular unstructured grid.

"""

from warnings import warn
from functools import cached_property
import subprocess
from io import StringIO
from functools import reduce

import numpy as np
from scipy.spatial import cKDTree
import netCDF4

import pandas as pd
import xarray as xr
from matplotlib.tri import Triangulation
from cartopy.crs import PlateCarree


class GridBase:
    """
    Parameters
    ----------
    node_index: iterable of node indices/labels
    x, y: iterables of node x and y coordinates
    cell_index: iterable of cell indices/labels
    cells: nx3 array of node indices

    TBD: factor z out of here and into GridZ
    """

    def __init__(
        self,
        node_index,
        x,
        y,
        cell_index,
        cells,
        node_data=None,
        cell_data=None,
        obc_nodes=None,
        crs=None,
        **kwarg,
    ):
        """
        Initializes a grid. It may be preferable to use one of the from_* methods.
        """
        super().__init__(**kwarg)
        self.crs = crs

        self.nodes = pd.DataFrame(
            {"x": x, "y": y},
            index=pd.Index(node_index, name="node_index"),
        )

        # default z = NaN
        self.nodes["z"] = np.nan
        if node_data is not None:
            for k, v in node_data.items():
                self.nodes[k] = v

        self.cells = pd.DataFrame(
            cells,
            columns=["node1", "node2", "node3"],
            index=pd.Index(cell_index, name="cell_index"),
        )
        if cell_data is not None:
            for k, v in cell_data.items():
                self.cells[k] = v

        if obc_nodes is None:
            self.obc_nodes = []
        else:
            self.obc_nodes = list(obc_nodes)

        self._copy_attrs = ["obc_nodes", "crs"]

    def copy(self):
        """
        Returns a copy of itself. Used to clear cached properties.

        """
        new = type(self)(
            node_index=self.node_index,
            x=self.x,
            y=self.y,
            cell_index=self.cell_index,
            cells=self.cells,
            node_data=self.node_data.to_dict("list"),
            **{attr: getattr(self, attr) for attr in self._copy_attrs},
        )
        new.nodes = new.nodes.astype(self.nodes.dtypes.to_dict())
        return new

    def reorder_node_indices(self, base=0, first_inds=None):
        """
        Coerce node indices to chosen base, cell indices to base 0,
        and return new grid.
        Any sequence of node indices will for instance become
        [base, ..., len(node_index)+base-1]
        and the cells and obc_nodes will be modified accordingly.

        If `first_inds` is supplied, put those indices first.
        """
        self = self.copy()
        old_to_new_nodes = self._get_index_mapper(base=base, first_inds=first_inds)
        self._remap_nodes(old_to_new_nodes)
        return self

    def reorder_cell_indices(self, base=0, first_inds=None):
        """
        Coerce cell indices to new order and return new grid instance.
        Any sequence of cell indices will for instance become
        [base, ..., len(cell_index)+base-1].
        If `first_inds` is supplied, put those indices first.
        """
        self = self.copy()
        old_to_new_cells = self._get_index_mapper(base=base, first_inds=first_inds)
        self.cells.index = self.cells.index.map(old_to_new_cells.get)
        self.cells = self.cells.sort_index()
        return self

    @staticmethod
    def _tile_coordinates(xy: pd.DataFrame, N: int):
        """See tile_nodes, tile_cells for usage"""
        from sklearn.neighbors import KDTree

        chunks = []
        xy = xy.copy()
        while len(xy):
            kdt = KDTree(xy.values, leaf_size=1, metric="euclidean")
            ii = kdt.query(
                xy.loc[xy.x == xy.x.min()].values,
                k=min(N, len(xy)),
                return_distance=False,
            )[0].tolist()
            inds = xy.index[ii].tolist()
            chunks.append(inds)
            xy = xy.drop(index=inds)
        return chunks

    def tile_nodes(self, N: int):
        """ """
        chunks = self._tile_coordinates(self.node_xy, N)
        chunks_flat = reduce(lambda x, y: x + y, chunks)
        return self.reorder_node_indices(first_inds=chunks_flat)

    def tile_cells(self, N: int):
        """ """
        xy = self.cell_xyz.rename(columns={"xc": "x", "yc": "y"})[["x", "y"]]
        chunks = self._tile_coordinates(xy, N)
        chunks_flat = reduce(lambda x, y: x + y, chunks)
        return self.reorder_cell_indices(first_inds=chunks_flat)

    def _get_index_mapper(self, base=0, first_inds=None, **_):
        if first_inds is None:
            ni_old = self.node_index.copy()
        else:
            remainder = [i for i in self.node_index if i not in first_inds]
            ni_old = list(first_inds) + remainder

        ni_new = pd.Index(list(range(len(ni_old))), dtype="int64", name="node_index")
        ni_new += base
        old_to_new_nodes = dict(zip(ni_old, ni_new))
        return old_to_new_nodes

    def _remap_nodes(self, old_to_new_nodes):
        node_dtypes = self.nodes.dtypes.to_dict()
        cell_dtypes = self.cells.dtypes.to_dict()

        self.nodes.index = self.nodes.index.map(old_to_new_nodes.get)
        self.nodes = self.nodes.sort_index()
        cells = self.cells.copy()
        self.cells[["node1", "node2", "node3"]] = cells[
            ["node1", "node2", "node3"]
        ].applymap(old_to_new_nodes.get)
        self.obc_nodes = [old_to_new_nodes[n] for n in self.obc_nodes]

        self.nodes = self.nodes.astype(node_dtypes)
        self.cells = self.cells.astype(cell_dtypes)

    # ============== Shorthand accessors ============================

    @property
    def node_index(self):
        return self.nodes.index

    @property
    def cell_index(self):
        return self.cells.index

    @property
    def x(self):
        """
        Node x-coordinate as numpy array
        """
        return self.nodes.x.to_numpy()

    @property
    def y(self):
        """
        Node y-coordinate as numpy array
        """
        return self.nodes.y.to_numpy()

    @property
    def z(self):
        """
        Node z-coordinate as numpy array
        """
        return self.nodes.z.to_numpy()

    @property
    def node_xy(self):
        """
        nodes with 'z' column left out.
        """
        return self.nodes[["x", "y"]]

    @property
    def xc(self):
        """
        Cell xc-coordinate as numpy array
        """
        return self.cell_xyz.xc.to_numpy()

    @property
    def yc(self):
        """
        Cell y-coordinate as numpy array
        """
        return self.cell_xyz.yc.to_numpy()

    @property
    def zc(self):
        """
        Cell y-coordinate as numpy array
        """
        return self.cell_xyz.zc.to_numpy()

    @property
    def tri(self):
        """
        Triangle simplices as numpy array
        """
        return self.cells[["node1", "node2", "node3"]].to_numpy()

    @property
    def node_number(self):
        return len(self.node_index)

    @property
    def cell_number(self):
        return len(self.cells)

    @property
    def node_data_dims(self):
        return [c for c in self.nodes.columns if c not in ["x", "y"]]

    @property
    def node_data(self):
        return self.nodes[self.node_data_dims]

    @property
    def cell_data_dims(self):
        return [c for c in self.cells.columns if c not in ["node1", "node2", "node3"]]

    @property
    def cells_data(self):
        return self.cells[self.cells_data_dims]

    # ============== Coordinates ================================

    @cached_property
    def cell_xyz(self):
        # Centroid coordinates
        return self._get_centroid_coordinates()

    @cached_property
    def cell_node_x(self):
        map_dict = self.nodes["x"].to_dict()
        return self.cells.applymap(map_dict.get)

    @cached_property
    def cell_node_y(self):
        map_dict = self.nodes["y"].to_dict()
        return self.cells.applymap(map_dict.get)

    @cached_property
    def cell_node_z(self):
        map_dict = self.nodes["z"].to_dict()
        return self.cells.applymap(map_dict.get)

    # ================= Overall grid qualifiers ==============================

    @property
    def is_valid(self):
        """
        Is the grid valid?

        TBD: add fvcom, ww3 standards?
        """
        raise NotImplementedError("TBD")
        return (
            not self._orphan_nodes
            and not self._orphan_cells
            # TBD: each cell must have at least two neighbor cells
        )

    @property
    def bounds(self) -> tuple:
        """
        (min x, min y, max x, max y) of the area covered by
        the target grid nodes and cells.
        """

        def _min(arr):
            """
            numpy min, permitting empty arrays
            """
            if len(arr):
                return arr.min()
            else:
                return np.nan

        def _max(arr):
            """
            numpy max, permitting empty arrays
            """
            if len(arr):
                return arr.max()
            else:
                return np.nan

        return (
            min(_min(self.x), _min(self.xc)),
            min(_min(self.y), _min(self.yc)),
            max(_max(self.x), _max(self.xc)),
            max(_max(self.y), _max(self.yc)),
        )


class GridIO(GridBase):
    """
    Reading and writing various file formats
    """

    # =================== Load from various file formats =====================

    @classmethod
    def from_smeshing(cls, fname, **kwarg):
        with open(fname, "r") as f:
            node_len = int(f.readline())
            nodes = np.loadtxt(f, delimiter=" ", max_rows=node_len)
            cell_len = int(f.readline())
            cells = np.loadtxt(f, delimiter=" ", max_rows=cell_len, dtype=int)
        return cls(
            node_index=range(node_len),
            x=nodes[:, 0],
            y=nodes[:, 1],
            cell_index=range(cell_len),
            cells=cells,
            obc_nodes=[],
            **kwarg,
        )

    @classmethod
    def from_ww3_netcdf(cls, fname, z_time_idx=None, **kwarg):
        """
        Read grid from a WW3 netcdf output file
        """
        import xarray as xr

        with xr.open_dataset(fname) as ds:

            return cls(
                node_index=ds.node + 1,
                x=ds.longitude,
                y=ds.latitude,
                node_data=dict(z=ds.dpt.isel(time=0)),
                cell_index=ds.element,
                cells=ds.tri,
                crs=PlateCarree(),
                obc_nodes=[],
                **kwarg,
            )

    @classmethod
    def from_fvcom_zarr(
        cls,
        fname,
        varnames=None,
        one_based_node_index=True,
        obc_file=None,
        crs=None,
        **kwarg,
    ):
        """
        Read grid from FVCOM output in zarr archive.

        `crs` kwarg is modified:. If varname=None, we can also pass a dictionary
        with keys 'xy' or 'lonlat' and values a `cartopy` CRS.
        The method then guesses if the model is run in cartesian or spherical
        coordinates, respectively, based on whether the netcdf file has values
        in x/y or lon/lat coordinates.
        For example: crs={'xy': ccrs.UTM(33), 'lonlat': ccrs.PlateCarree()}
        """
        with xr.open_zarr(fname) as ds:
            if varnames is None:
                varnames = dict(
                    node_index="node",
                    cell_index="nele",
                    cells="nv",
                    node_data=dict(z="h"),
                )
                if all(ds["lon"].values == 0) and all(ds["lat"].values == 0):
                    varnames.update(dict(x="x", y="y"))
                    if isinstance(crs, dict):
                        crs = crs["xy"]
                elif all(ds["x"].values == 0) and all(ds["y"].values == 0):
                    varnames.update(dict(x="lon", y="lat"))
                    if isinstance(crs, dict):
                        crs = crs["lonlat"]

            cells = ds[varnames["cells"]]
            tri = cells.transpose(varnames["cell_index"], "three").values

        new = cls(
            node_index=np.arange(len(ds[varnames["node_index"]])) + 1,
            x=ds[varnames["x"]].values,
            y=ds[varnames["y"]].values,
            node_data={k: ds[v].values for k, v in varnames["node_data"].items()},
            cell_index=np.arange(len(ds[varnames["cell_index"]])),
            cells=tri,
            crs=crs,
            **kwarg,
        )

        if obc_file is not None:
            if new.obc_nodes is None or not new.obc_nodes:
                # only parse file if obc_nodes not supplied directly
                new.parse_obc_nodes(obc_file)
            else:
                warn("Not setting obc_nodes from file")

        return new.reorder_node_indices(base=1)

    @classmethod
    def from_fvcom_netcdf(
        cls,
        fname,
        varnames=None,
        one_based_node_index=True,
        obc_file=None,
        crs=None,
        **kwarg,
    ):
        """
        Read grid from FVCOM output file.

        `crs` kwarg is modified:. If varname=None, we can also pass a dictionary
        with keys 'xy' or 'lonlat' and values a `cartopy` CRS.
        The method then guesses if the model is run in cartesian or spherical
        coordinates, respectively, based on whether the netcdf file has values
        in x/y or lon/lat coordinates.
        For example: crs={'xy': ccrs.UTM(33), 'lonlat': ccrs.PlateCarree()}
        """
        with netCDF4.Dataset(fname) as f:
            if varnames is None:
                varnames = dict(
                    node_index="node",
                    cell_index="nele",
                    cells="nv",
                    node_data=dict(z="h"),
                )
                if all(f["lon"][:] == 0) and all(f["lat"][:] == 0):
                    varnames.update(dict(x="x", y="y"))
                    if isinstance(crs, dict):
                        crs = crs["xy"]
                elif all(f["x"][:] == 0) and all(f["y"][:] == 0):
                    varnames.update(dict(x="lon", y="lat"))
                    if isinstance(crs, dict):
                        crs = crs["lonlat"]

            cells = f[varnames["cells"]]
            if f.dimensions[varnames["cell_index"]].name == cells.dimensions[0]:
                tri = cells[:, :]
            elif f.dimensions[varnames["cell_index"]].name == cells.dimensions[1]:
                tri = cells[:, :].T

            new = cls(
                node_index=np.arange(f.dimensions[varnames["node_index"]].size) + 1,
                x=f[varnames["x"]][:],
                y=f[varnames["y"]][:],
                node_data={k: f[v][:] for k, v in varnames["node_data"].items()},
                cell_index=np.arange(f.dimensions[varnames["cell_index"]].size),
                cells=tri,
                crs=crs,
                **kwarg,
            )

        if obc_file is not None:
            if new.obc_nodes is None or not new.obc_nodes:
                # only parse file if obc_nodes not supplied directly
                new.parse_obc_nodes(obc_file)
            else:
                warn("Not setting obc_nodes from file")

        return new.reorder_node_indices(base=1)

    @classmethod
    def from_fvcom_dat(cls, grd_file, obc_file=None, dep_file=None, **kwarg):
        """
        Load from FVCOM's .dat format (consisting of several files).

        TBD: add remaining .dat files
        """

        with open(grd_file) as f:
            name1, count1 = f.readline().strip().split("=")
            name2, count2 = f.readline().strip().split("=")
            if "cell" in name1.lower() and "node" in name2.lower():
                cell_number = int(count1.strip())
                node_number = int(count2.strip())
            elif "cell" in name2.lower() and "node" in name1.lower():
                cell_number = int(count2.strip())
                node_number = int(count1.strip())
            else:
                raise ValueError("Could not determine node/cell numbers")
            # cells
            arr = np.loadtxt(f, delimiter=" ", max_rows=cell_number)
            grd_simplices = pd.DataFrame(
                arr[:, 1:4], columns=["node1", "node2", "node3"]
            )
            # nodes
            arr = np.loadtxt(f, delimiter=" ", max_rows=node_number)
            cor = pd.DataFrame(arr[:, 1:3], columns=["x", "y"])

        cor.index += 1  # FVCOM numbering starts implicitly at 1

        node_data = {}
        if dep_file is not None:
            node_data["z"] = pd.read_csv(
                dep_file, delim_whitespace=True, skiprows=1, usecols=[2], names=["z"]
            ).z.to_list()

        new = cls(
            node_index=cor.index.to_numpy(),
            x=cor.x.to_numpy(),
            y=cor.y.to_numpy(),
            node_data=node_data,
            cell_index=grd_simplices.index.to_numpy(),
            cells=grd_simplices.to_numpy(),
            **kwarg,
        )

        if obc_file is not None:
            if new.obc_nodes is None or not new.obc_nodes:
                # only parse file if obc_nodes not supplied directly
                new.parse_obc_nodes(obc_file)
            else:
                warn("Not setting obc_nodes from file")

        return new.reorder_node_indices(base=1)

    def parse_obc_nodes(self, obc_file):
        obc_nodes = pd.read_csv(
            obc_file, delim_whitespace=True, skiprows=1, names=["index", "node", "type"]
        ).node.to_list()

        self.obc_nodes = obc_nodes

    @classmethod
    def from_2dm(cls, fname, **kwarg):
        """
        Load from SMS .2dm format.
        """

        def _count_header_lines_2dm(fname):
            with open(fname) as f:
                ctr = 0
                while f.readline()[:3] not in ["E3T", "ND ", "NS "]:
                    ctr += 1
            return ctr

        skiprows = _count_header_lines_2dm(fname)
        df = pd.read_csv(
            fname,
            skiprows=skiprows,
            index_col=0,
            names=list(range(5)),
            usecols=list(range(5)),
            delimiter=" ",
        )

        df_cells = (
            df.loc["E3T"]
            .rename(columns={1: "cell_index", 2: "node1", 3: "node2", 4: "node3"})
            .reset_index(drop=True)
            .set_index("cell_index")
            .astype("int")
        )

        df_nodes = (
            df.loc["ND"]
            .rename(columns={1: "node_index", 2: "x", 3: "y", 4: "z"})
            .reset_index(drop=True)
            .set_index("node_index")
        )

        df_cells.index = df_cells.index.astype("int")
        df_nodes.index = df_nodes.index.astype("int")

        def _extract_2dm_tag(fname, tag):
            proc = subprocess.Popen(["grep", tag, fname], stdout=subprocess.PIPE)
            return proc.stdout.read().decode()

        node_strings = _extract_2dm_tag(fname, "NS")
        if node_strings:
            df_obc = pd.read_csv(
                StringIO(node_strings), index_col=0, delim_whitespace=True, header=None
            )
            arr = df_obc.to_numpy()
            has_neg_node = np.any(arr < 0, axis=1)
            endlines = list(np.where(has_neg_node)[0])
            # split df_obc up into chunks that contain one nodestring each
            dfs_obc = [
                df_obc.iloc[start + 1 : end + 1]
                for start, end in zip([-1] + endlines[:-1], endlines)
            ]

            def _get_nodestrings_from_single_df(df):
                arr = df.to_numpy()
                has_neg_node = np.any(arr < 0, axis=1)
                assert sum(has_neg_node) == 1  # verify there's only one nodestring
                arrf = arr.flatten()
                arrf = arrf[
                    : (arrf < 0).argmax() + 1
                ]  # include up to and including the negative node
                obc_nodes = np.abs(arrf).astype("int")
                return obc_nodes

            obc_nodes_all = np.concatenate(
                [_get_nodestrings_from_single_df(df) for df in dfs_obc]
            )
        else:
            obc_nodes_all = []

        return cls(
            node_index=df_nodes.index,
            x=df_nodes.x.to_numpy(),
            y=df_nodes.y.to_numpy(),
            cell_index=df_cells.index.to_numpy(),
            cells=df_cells.to_numpy(),
            obc_nodes=obc_nodes_all,
            node_data=dict(z=df_nodes["z"]),
            **kwarg,
        )

    @classmethod
    def from_msh(cls, fname, **kwarg):
        """
        Reads (wavewatch3) GMSH files.
        """
        import meshio

        o = meshio.read(fname)
        xyz = o.points
        node_len, _ = xyz.shape
        tri = o.cells_dict["triangle"]
        cell_len, _ = tri.shape

        return cls(
            node_index=list(range(node_len)),
            x=xyz[:, 0],
            y=xyz[:, 1],
            cell_index=list(range(cell_len)),
            cells=tri,
            node_data=dict(z=xyz[:, 2]),
            obc_nodes=list(o.cells_dict["vertex"].squeeze()),
            **kwarg,
        )

    # =================== Write to various file formats ===============

    def to_2dm(self, fname):
        def _nodes_as_text(self):
            df = self.nodes.reset_index()
            df["geotype"] = "ND"
            if "z" not in df.columns:
                df["z"] = 0.00000001
            df = df.reindex(["geotype", "node_index", "x", "y", "z"], axis=1).set_index(
                "geotype"
            )
            return df.to_csv(sep=" ", header=False)

        def _cells_as_text(self):
            df = self.cells.reset_index()
            df["geotype"] = "E3T"

            df = df.reindex(
                ["geotype", "cell_index", "node1", "node2", "node3", "cell_index"],
                axis=1,
            ).set_index("geotype")
            return df.to_csv(sep=" ", header=False)

        def _obc_as_text(self):
            obc = self.obc_nodes.copy()
            if obc:
                obc[-1] *= -1
                df = pd.DataFrame(obc, columns=["obc"])
                df["geotype"] = "NS"
                df = df.reindex(["geotype", "obc"], axis=1).set_index("geotype")
                # fvgrid.read_sms_mesh is stupid, so it really needs that second space here...:
                csv_string = df.to_csv(sep=" ", header=False)
                return csv_string.replace("NS", "NS ")
            else:
                return ""

        with open(fname, "w") as f:
            f.write('MESH2D\nMESHNAME ""\n')
            f.write(_cells_as_text(self))
            f.write(_nodes_as_text(self))
            f.write(_obc_as_text(self))

    def to_fvcom_dat(self, fname_base):
        self = self.reorder_node_indices(base=1)
        self.cells.index = range(1, self.cell_number + 1)

        with open(f"{fname_base}_grd.dat", "w") as f:
            f.write(f"Node Number = {self.node_number}\n")
            f.write(f"Cell Number = {self.cell_number}\n")
            arr = np.concatenate(
                [
                    self.cell_index.to_numpy()[:, np.newaxis],
                    self.tri,
                    self.cell_index.to_numpy()[:, np.newaxis],
                ],
                axis=1,
            )
            np.savetxt(f, arr, fmt="%d %d %d %d %d")
            arr = np.stack(
                [
                    self.node_index.to_numpy(),
                    self.x,
                    self.y,
                    np.zeros((self.node_number,)),
                ],
                axis=1,
            )
            np.savetxt(f, arr, fmt="%d %f %f %f")

        with open(f"{fname_base}_dep.dat", "w") as f:
            f.write(f"Node Number = {self.node_number}\n")
            arr = np.stack([self.x, self.y, self.z], axis=1)
            np.savetxt(f, arr, fmt="%f %f %f")

        with open(f"{fname_base}_obc.dat", "w") as f:
            N = len(self.obc_nodes)
            f.write(f"OBC Node Number = {N}\n")
            arr = np.stack(
                [
                    np.arange(N) + 1,
                    np.array(self.obc_nodes),
                    np.ones((N,)),
                ],
                axis=1,
            )
            np.savetxt(f, arr, fmt="%d %d %d")

    def to_msh(self, fname):
        with open(fname, "w") as f:
            # Write header
            f.write("$MeshFormat\n")
            f.write("2 0 8\n")
            f.write("$EndMeshFormat\n")

            # Write Nodes
            arr_node = self.nodes[["x", "y", "z"]].reset_index().to_numpy()
            fmt_node = "%10.0f%22.8f%22.8f%22.8f"

            f.write("$Nodes\n")
            f.write(f"{self.node_number:12.0f}\n")
            np.savetxt(f, arr_node, fmt=fmt_node)
            f.write("$EndNodes\n")

            # Write Elements
            N_bound = len(self.obc_nodes)
            arr_bound = np.stack(
                [
                    np.arange(1, N_bound + 1),
                    N_bound * [15],
                    N_bound * [2],
                    N_bound * [1],
                    N_bound * [0],
                    self.obc_nodes,
                ]
            ).transpose()
            fmt_bound = "%10.0f%10.0f%10.0f%10.0f%10.0f%10.0f"

            N_ele = len(self.tri)
            arr_ele = np.stack(
                [
                    np.arange(0, N_ele) + N_bound,
                    N_ele * [2],
                    N_ele * [3],
                    N_ele * [0],
                    np.arange(0, N_ele),
                    N_ele * [0],
                    self.tri[:, 0],
                    self.tri[:, 1],
                    self.tri[:, 2],
                ]
            ).transpose()
            fmt_ele = "%8.0f%8.0f%8.0f%8.0f%8.0f%8.0f%8.0f%8.0f%8.0f"

            f.write("$Elements\n")
            f.write(f"{self.cell_number+len(self.obc_nodes):12.0f}\n")
            np.savetxt(f, arr_bound, fmt=fmt_bound)
            np.savetxt(f, arr_ele, fmt=fmt_ele)
            f.write("$EndElements\n")

    def mesh_polygon_to_shp(self, fname: str):
        """Export all cell edges as a MultiLine object to shapefile"""
        import shapely as shp
        import geopandas as gpd
        import cartopy.crs as ccrs

        # convert Grid to shapely polygon
        def xyij(i, j):
            return np.concat(
                (
                    self.cell_node_x[[f"node{i}", f"node{j}"]].values,
                    self.cell_node_y[[f"node{i}", f"node{j}"]].values,
                ),
                axis=1,
            )

        xy = np.concat([xyij(1, 2), xyij(2, 3), (xyij(3, 1))], axis=0)

        poly = shp.unary_union(
            [shp.LineString([(x0, y0), (x1, y1)]) for (x0, x1, y0, y1) in xy]
        )

        crs = self.crs
        if isinstance(crs, ccrs.PlateCarree):
            crs = "epsg:4326"

        gdf = gpd.GeoSeries([poly], crs=crs, name="grid").to_frame()
        gdf.to_file(fname)


class GridNx(GridBase):

    @cached_property
    def networkx(self):
        cells = self.cells
        edges = (
            list(zip(cells.node1, cells.node2))
            + list(zip(cells.node1, cells.node3))
            + list(zip(cells.node2, cells.node3))
        )

        import networkx as nx

        graph = nx.Graph()
        graph.add_edges_from(edges)
        return graph


class GridCutter(GridBase):
    # =============== Subgrid =================================

    def draw_polygon(self):
        import holoviews as hv
        import geoviews as gv

        gv.extension("bokeh")

        z = self.plot_node_data(self.nodes[["z"]])
        poly = gv.Polygons([], crs=self.crs)

        self._polydraw_stream = hv.streams.PolyDraw(
            source=poly,
            drag=True,
            num_objects=2,
            show_vertices=True,
            styles={
                "fill_color": ["red"],
                "fill_alpha": [0.4],
            },
        )
        layout = z * poly
        return layout.opts(active_tools=["poly_draw"])

    def get_nodes_in_polygon(self, poly):
        """
        poly: Shapely polygon
        """
        import geopandas as gpd

        points = gpd.points_from_xy(self.x, self.y)
        return gpd.GeoSeries(points, index=self.node_index).apply(poly.contains)

    @property
    def nodes_in_drawn_polygon(self):
        from shapely.geometry import Polygon

        poly = Polygon(
            zip(
                self._polydraw_stream.data["xs"][0], self._polydraw_stream.data["ys"][0]
            )
        )
        in_poly = self.get_nodes_in_polygon(poly)
        inds = self.node_index[in_poly]
        return inds

    def crop(self, inds, buffer: int = 0):
        """
        Crop grid.

        Parameters
        ----------
            inds: node indices
            buffer: integer, how many layers of cells to add to cropped grid
        """
        for _ in range(buffer):
            inds = self._add_one_node_layer_around_nodes(inds)

        nodes_trunc = self.nodes.loc[inds]
        node_data_trunc = self.node_data.loc[inds]
        cells_trunc = self.cells[self.cells.isin(nodes_trunc.index).all(axis=1)]

        subgrid = type(self)(
            nodes_trunc.index,
            nodes_trunc.x,
            nodes_trunc.y,
            cells_trunc.index,
            cells_trunc,
            node_data=node_data_trunc,
            **{attr: getattr(self, attr) for attr in self._copy_attrs},
        )
        # subgrid._truncate_until_valid()
        return subgrid

    def regrid_node_data(self, data, Nx=50, Ny=50):
        """
        Average `data` over N bins in each direction.
        """
        df = self.regular_node_mask(Nx=Nx, Ny=Ny)
        df["data"] = data
        return df.groupby(["x", "y"]).mean()

    def regrid_cell_data(self, data, Nx=50, Ny=50):
        df = self.regular_cell_mask(Nx=Nx, Ny=Ny)
        df["data"] = data
        return df.groupby(["x", "y"]).mean()

    def regular_node_mask(self, Nx, Ny):
        xmin, xmax = self.bounds[::2]
        ymin, ymax = self.bounds[1::2]
        xx = np.linspace(xmin, xmax, Nx + 1)
        yy = np.linspace(ymin, ymax, Ny + 1)

        xl = pd.cut(self.nodes["x"], xx, labels=xx[:-1] + (xx[1] - xx[0]) / 2)
        yl = pd.cut(self.nodes["y"], yy, labels=yy[:-1] + (yy[1] - yy[0]) / 2)
        return pd.DataFrame({"x": xl, "y": yl}, index=self.node_index)

    def regular_cell_mask(self, N=50):
        xmin, xmax = self.bounds[::2]
        ymin, ymax = self.bounds[1::2]
        xx = np.linspace(xmin, xmax, Nx + 1)
        yy = np.linspace(ymin, ymax, Ny + 1)

        xl = pd.cut(self.cell_xyz["xc"], xx, labels=xx[:-1] + (xx[1] - xx[0]) / 2)
        yl = pd.cut(self.cell_xyz["yc"], yy, labels=yy[:-1] + (yy[1] - yy[0]) / 2)
        return pd.DataFrame({"x": xl, "y": yl}, index=self.cell_index)

    def reproject(self, to_crs):
        new = self.copy()
        xyz = to_crs.transform_points(new.crs, new.nodes.x, new.nodes.y)
        new.nodes.x = xyz[:, 0]
        new.nodes.y = xyz[:, 1]
        new.crs = to_crs
        return new


class GridGeometry(GridBase):
    # ============== Neighbor searches ================================

    @property
    def cell_neighbor_cell_index(self):
        """
        For each cell, enumerate the up to three neighboring cells. <NA> means a
        missing cell (i.e., boundary cell).

        From MPL docs:
        For each triangle, the indices of the three triangles that share the same
        edges, or -1 if there is no such neighboring triangle. neighbors[i, j] is
        the triangle that is the neighbor to the edge from point index triangles[i, j]
        to point index triangles[i, (j+1)%3].
        """
        # pass to 0-based indexing
        tri = self.reorder_node_indices(base=0).tri
        neighbors = Triangulation(
            self.nodes.x,
            self.nodes.y,
            triangles=tri,
        ).neighbors
        df = pd.DataFrame(
            neighbors, columns=["cell1", "cell2", "cell3"], index=self.cell_index
        )
        # pass back to arbitrary labels
        # Int64 is a pandas datatype that allows <NA> values for integers
        df = df.applymap(dict(enumerate(self.cell_index)).get).astype("Int64")
        return df

    @cached_property
    def node_neighbor_cell_indices(self):
        """
        A series where each node index has an associated set of neighbor cell indices
        """
        df = self.cells
        # Series where index is node_index and content is cell_index
        df = df.stack().droplevel(1)
        # invert node_index and cell_index
        df = pd.DataFrame(df.index, index=df).sort_index()
        #
        s = df.groupby(df.index).cell_index.apply(set).rename(None)
        return s

    @cached_property
    def node_neighbor_node_indices(self):
        """
        A series where each node index has an associated set of node cell indices
        """
        # lists of nodes contained by each cell surrounding a node
        cell_index_to_nodes_dict = {
            idx: r.to_list() for idx, r in self.cells.iterrows()
        }
        s = self.node_neighbor_cell_indices
        s = s.apply(lambda x: {ci for i in x for ci in cell_index_to_nodes_dict[i]})
        # remove the center node itself
        s = pd.Series(
            {
                nodeid: surrounding_nodes - {nodeid}
                for nodeid, surrounding_nodes in s.items()
            }
        )
        return s

    def get_nodes_in_radius(self, x, y, radius):
        """
        For x, y floats: get list of node indices
        For x, y list-like: get array of lists

        OBS: This method was modified to align on node_index, not just counting from 0.
        """
        scalar_input = False
        if np.array(x).shape == ():
            scalar_input = True
            x = [x]
            y = [y]
        n1 = np.array(list(zip(x, y)))
        n2 = np.array(list(zip(self.x, self.y)))
        btree = cKDTree(n2)
        idx = btree.query_ball_point(n1, r=radius)
        if scalar_input:
            idx = idx[0]
        return list(self.node_index[idx])

    @staticmethod
    def _build_tree(x, y):
        """
        For points with coordinates (x0s[0], y0s[0]), ..., return (for each)
        nearest node indices and distances to each
        """
        from scipy.spatial import cKDTree

        n2 = np.array(list(zip(x, y)))
        return cKDTree(n2)

    def get_nodes_nearest(self, x0s, y0s):
        """
        For points with coordinates (x0s[0], y0s[0]), ..., return (for each)
        nearest node indices and distances to each
        """
        n1 = np.array(list(zip(x0s, y0s)))
        btree = self._build_tree(self.x, self.y)
        distances, indices_nearest = btree.query(n1, k=1)
        return list(self.node_index[indices_nearest]), list(distances)

    def get_node_nearest(self, x0, y0):
        """
        For a single point (x0, y0), return nearest node index and distance to it
        """
        inds, distances = self.get_nodes_nearest([x0], [y0])
        assert len(inds) == 1
        assert len(distances) == 1
        return inds[0], distances[0]

    def get_cells_nearest(self, x0s, y0s):
        """
        For points with coordinates (x0s[0], y0s[0]), ..., return (for each)
        nearest cell indices and distances to each
        """
        n1 = np.array(list(zip(x0s, y0s)))
        btree = self._build_tree(self.xc, self.yc)
        distances, indices_nearest = btree.query(n1, k=1)
        return list(self.cell_index[indices_nearest]), list(distances)

    def get_cell_nearest(self, x0, y0):
        """
        For a single point (x0, y0), return nearest cell index and distance to it
        """
        inds, distances = self.get_cells_nearest([x0], [y0])
        assert len(inds) == 1
        assert len(distances) == 1
        return inds[0], distances[0]

    def get_cells_containing(self, x0s, y0s):
        """
        Return an array with the cell_index of the cell that contains each of the points
        (x0s, y0s). NaN indicates points outside the grid.
        Only returns one cell, even if point is exactly on the edge between two cells!
        """
        ds = self.cell_node_x.to_xarray().rename(
            {f"node{i}": f"x{i}" for i in range(1, 4)}
        )
        ds = ds.merge(
            self.cell_node_y.to_xarray().rename(
                {f"node{i}": f"y{i}" for i in range(1, 4)}
            )
        )
        ds["x0"] = ("pts", x0s)
        ds["y0"] = ("pts", y0s)

        def crossprod(a, b):
            return a[0] * b[1] - b[0] * a[1]

        def diff(a, b):
            return b[0] - a[0], b[1] - a[1]

        def sameside(p1, p2, a, b):
            """
            Whether p1 and p2 are on the same side of line a-b.
            """
            cp1 = crossprod(diff(b, a), diff(p1, a))
            cp2 = crossprod(diff(b, a), diff(p2, a))
            return (cp1 * cp2) >= 0

        p = (ds.x0, ds.y0)
        a = (ds.x1, ds.y1)
        b = (ds.x2, ds.y2)
        c = (ds.x3, ds.y3)

        ds["isinside"] = (
            sameside(p, a, b, c) & sameside(p, c, a, b) & sameside(p, b, c, a)
        )
        has_any = ds.isinside.any("cell_index")
        return ds.isinside.argmax("cell_index").where(has_any).values

    def _add_one_node_layer_around_nodes(self, inds):
        inds_buffered = set(
            [
                node
                for nodes in (
                    self.node_neighbor_node_indices.loc[list(set(inds))].to_list()
                )
                for node in nodes
            ]
        )
        return list(inds_buffered.union(set(inds)))

    def _add_one_cell_layer_around_cells(self, inds):
        inds_buffered = set(
            [node for node in self.cell_neighbor_cell_index.loc[inds].stack().unique()]
        )
        return inds_buffered.union(set(inds))

    def expand_connected_around(self, origin: int, on: str, mask=None):
        """
        origin: node or cell label
        on: 'node' or 'cell'
        """
        if on == "node":
            expand_fun = g._add_one_node_layer_around_nodes
        elif on == "cell":
            expand_fun = g._add_one_cell_layer_around_cells

        N = 1  # dummy
        while N:
            inds_expanded = expand_fun(list(inds)).intersection(mask)
            new_inds = inds_expanded.difference(inds)
            N = len(new_inds)
            inds = inds_expanded
        return inds

    @property
    def node_is_boundary(self):
        # only interior nodes are surrounded by as many cells as nodes
        return self.node_neighbor_cell_indices.apply(
            len
        ) != self.node_neighbor_node_indices.apply(len)

    @cached_property
    def obc_cells(self):
        """
        An obc cell contains at least two obc nodes
        """
        contains_obc_nodes = self.cells.isin(self.obc_nodes).sum(axis=1) >= 2
        return list(np.where(contains_obc_nodes)[0])

    @property
    def cell_area(self):
        """
        Computes the area of each cell.
        """
        crossprod = self._triangle_side_cross_product
        return 0.5 * crossprod.abs()

    @property
    def cell_orientation(self):
        """
        Whether triangles are numbered clockwise (cw) or counter-clockwise (ccw).
        """
        get_orient = lambda b: {
            True: "cw",
            False: "ccw",
        }.get(b > 0)
        return self._triangle_side_cross_product.apply(get_orient)

    def invert_cell_orientation(self):
        node2 = self.cells["node2"]
        node3 = self.cells["node3"]
        self.cells["node2"] = node3
        self.cells["node3"] = node2
        return self.copy()

    def align_cell_orientation(self, orientation):
        if orientation == "cw":
            inds = self._triangle_side_cross_product < 0
        elif orientation == "ccw":
            inds = self._triangle_side_cross_product > 0
        else:
            raise ValueError('Supply one of {"cw", "ccw"}')

        cells = self.cells.loc[inds]
        node2 = cells["node2"]
        self.cells.loc[inds, "node2"] = cells["node3"]
        self.cells.loc[inds, "node3"] = node2
        return self.copy()

    @property
    def node_area_approx(self):
        """
        Attribute to each node a third of each surrounding cell.

        TBD: Check if this is exact in the sense of self.get_node_area.
        (It is much faster than iteration over self.get_node_area.)
        """
        cell2area_dict = self.cell_area.to_dict()

        def _sum_neighbor_cell_areas(the_set):
            return sum(cell2area_dict.get(s) for s in the_set) / 3

        neighb = self.node_neighbor_cell_indices.to_frame("inds")
        return neighb.applymap(_sum_neighbor_cell_areas)["inds"].rename("node_area")

    def get_node_area(self, node_index):
        """
        Returns the area that belongs to a node (see FVCOM manual p.68)
        """
        neighbor_cells = self.node_neighbor_cell_indices.loc[node_index]
        return sum(
            [
                self._get_cell_slice_area_belonging_to_node(node_index, cell_index)
                for cell_index in neighbor_cells
            ]
        )

    def _get_cell_slice_area_belonging_to_node(self, node_index, cell_index):
        """
        Returns that part of an area around a node that belongs into a certain cell.

        See the manual p. 68
        By definition this is the area between:
            1) the node
            2) the point halfway between the node and one of the other nodes of the cell
            3) the centroid of the cell
            4) the point halfway between the node and the other of the other nodes of the cell
        """
        from shapely.geometry import Polygon

        xy0 = self.node_xy.loc[node_index].to_numpy()

        other_nodes = [n for n in self.cells.loc[cell_index] if n != node_index]
        xy1 = self.node_xy.loc[other_nodes[0]].to_numpy()
        xy2 = self.node_xy.loc[other_nodes[1]].to_numpy()

        xyc = self.cell_xyz[["xc", "yc"]].loc[cell_index].to_numpy()

        return Polygon([xy0, (xy0 + xy1) / 2, xyc, (xy0 + xy2) / 2]).area

    def _total_surrounding_angle(self, node_index):
        neighbor_cells = self.get_neighbor_cells(node_index)
        return sum(
            [
                self.opening_angle(node_index, cell_index)
                for cell_index in neighbor_cells
            ]
        )

    def _opening_angle(self, node_index, cell_index):
        """
        Returns the opening angle of a triangle at a certain node.
        """
        other_nodes = [n for n in self.cells.loc[cell_index] if n != node_index]
        xy0 = self.node_xy.loc[node_index].to_numpy()
        xy1 = self.node_xy.loc[other_nodes[0]].to_numpy()
        xy2 = self.node_xy.loc[other_nodes[1]].to_numpy()

        # let our node be opposite side C
        C = np.linalg.norm(xy1 - xy2)
        A = np.linalg.norm(xy1 - xy0)
        B = np.linalg.norm(xy2 - xy0)

        # so angle c is:
        return np.arccos((A**2 + B**2 - C**2) / (2 * A * B)) * 180 / np.pi

    # ============== Length computations ============================

    @cached_property
    def cell_edge_length(self):
        xy = np.concatenate(
            [
                self.cell_node_x.to_numpy()[..., np.newaxis],
                self.cell_node_y.to_numpy()[..., np.newaxis],
            ],
            axis=2,
        )

        a = np.linalg.norm(xy[:, 0, :] - xy[:, 1, :], axis=1)
        b = np.linalg.norm(xy[:, 1, :] - xy[:, 2, :], axis=1)
        c = np.linalg.norm(xy[:, 0, :] - xy[:, 2, :], axis=1)

        return pd.DataFrame({"edge1": a, "edge2": b, "edge3": c}, index=self.cell_index)

    def _remove_nodes(self, nodes):
        """
        Remove some nodes.

        Note
        ----
        Some cells may become orphans in the process.
        """
        self.nodes = self.nodes.drop(index=nodes)

    def _remove_cells(self, cells):
        """
        Remove some cells.

        Note
        ----
        Some nodes may become orphans in the process.
        """
        self.cells = self.cells.drop(index=cells)

    @property
    def _orphan_nodes(self):
        """
        Nodes that are not part of any cell.
        """
        nodes_in_cells = self.node_index.isin(self.cells.stack().unique())
        return self.node_index[~nodes_in_cells].to_list()

    @property
    def _orphan_cells(self):
        """
        Cells composed of nodes that are not part of the grid (anymore).
        """
        all_nodes_of_cell_exist = self.cells.isin(self.node_index).all(axis=1)
        return all_nodes_of_cell_exist.index[~all_nodes_of_cell_exist].to_list()

    def _truncate_until_valid(self):
        raise NotImplementedError("think about this a bit more")
        while not self.is_valid:
            self._remove_cells(self._orphan_cells)
            self._remove_nodes(self._orphan_nodes)
        return self.copy()

    @cached_property
    def _triangle_side_cross_product(self):
        return (self.cell_node_y.node2 - self.cell_node_y.node1) * (
            self.cell_node_x.node3 - self.cell_node_x.node2
        ) - (self.cell_node_x.node2 - self.cell_node_x.node1) * (
            self.cell_node_y.node3 - self.cell_node_y.node2
        )

    def _get_centroid_coordinates(self):
        """ "
        Calculate centroid (i.e. average) coordinates of each cell
        """
        xc = self.cell_node_x.mean(axis=1).to_numpy()
        yc = self.cell_node_y.mean(axis=1).to_numpy()
        zc = self.cell_node_z.mean(axis=1).to_numpy()

        return pd.DataFrame({"xc": xc, "yc": yc, "zc": zc}, index=self.cell_index)

    @cached_property
    def shape_coefs(
        self,
    ):  # -> tuple[Float[np.ndarray, "four cell"], Float[np.ndarray, "four cell"]]:
        """
        This function is used to calculate the coefficients for a linear function on the x-y plane:
            r(x, y; phai) = phai_c + cofa1 * x + cofa2 * y

        Unlike the FVCOM implementation, this returns NaNs for boundary elements (FVCOM returns zeros).

        Parameters
        ----------
        xc, yc : np.ndarray, list-like
            Element centre coordinates (cartesian coordinates)
        nbe : np.ndarray
            The three element IDs which surround each element.
        isbce : np.ndarray
            Flag for whether a given element is on the grid boundary.

        Returns
        -------
        a1u : np.ndarray
            Interpolant in the x direction.
        a2u : np.ndarray
            Interpolant in the y direction.

        Notes
        -----
        This code is more or less directly taken from pyfvcom's `shape_coefficients(xc, yc, nbe, isbce)`.
        There may have to be optimisation in the future.
        """
        xc = self.xc
        yc = self.yc
        isbce = self.cell_neighbor_cell_index.isnull().any(axis=1).values
        nbe = self.cell_neighbor_cell_index.values

        a1u = np.empty((len(xc), 4))
        a2u = np.empty((len(xc), 4))
        a1u[:] = np.nan
        a2u[:] = np.nan
        non_boundary_indices = np.arange(len(xc))[~isbce]
        for i in non_boundary_indices:
            y1 = (yc[nbe[i, 0]] - yc[i]) / 1000
            y2 = (yc[nbe[i, 1]] - yc[i]) / 1000
            y3 = (yc[nbe[i, 2]] - yc[i]) / 1000
            x1 = (xc[nbe[i, 0]] - xc[i]) / 1000
            x2 = (xc[nbe[i, 1]] - xc[i]) / 1000
            x3 = (xc[nbe[i, 2]] - xc[i]) / 1000

            delt = (
                (x1 * y2 - x2 * y1) ** 2
                + (x1 * y3 - x3 * y1) ** 2
                + (x2 * y3 - x3 * y2) ** 2
            ) * 1000

            a1u[i, 0] = (y1 + y2 + y3) * (x1 * y1 + x2 * y2 + x3 * y3) - (
                x1 + x2 + x3
            ) * (y1**2 + y2**2 + y3**2)
            a1u[i, 0] = a1u[i, 0] / delt
            a1u[i, 1] = (y1**2 + y2**2 + y3**2) * x1 - (
                x1 * y1 + x2 * y2 + x3 * y3
            ) * y1
            a1u[i, 1] = a1u[i, 1] / delt
            a1u[i, 2] = (y1**2 + y2**2 + y3**2) * x2 - (
                x1 * y1 + x2 * y2 + x3 * y3
            ) * y2
            a1u[i, 2] = a1u[i, 2] / delt
            a1u[i, 3] = (y1**2 + y2**2 + y3**2) * x3 - (
                x1 * y1 + x2 * y2 + x3 * y3
            ) * y3
            a1u[i, 3] = a1u[i, 3] / delt

            a2u[i, 0] = (x1 + x2 + x3) * (x1 * y1 + x2 * y2 + x3 * y3) - (
                y1 + y2 + y3
            ) * (x1**2 + x2**2 + x3**2)
            a2u[i, 0] = a2u[i, 0] / delt
            a2u[i, 1] = (x1**2 + x2**2 + x3**2) * y1 - (
                x1 * y1 + x2 * y2 + x3 * y3
            ) * x1
            a2u[i, 1] = a2u[i, 1] / delt
            a2u[i, 2] = (x1**2 + x2**2 + x3**2) * y2 - (
                x1 * y1 + x2 * y2 + x3 * y3
            ) * x2
            a2u[i, 2] = a2u[i, 2] / delt
            a2u[i, 3] = (x1**2 + x2**2 + x3**2) * y3 - (
                x1 * y1 + x2 * y2 + x3 * y3
            ) * x3
            a2u[i, 3] = a2u[i, 3] / delt

        # Return transposed arrays to match what gets read in from a netCDF file.
        return a1u.T, a2u.T


class GridPlot(GridBase):
    """
    Plots data on nodes and cells
    """

    def plot_nodes(self, rasterize=False, inds=None):
        import geoviews as gv

        gv.extension("bokeh")
        from holoviews.operation.datashader import dynspread, rasterize as rasterize_op

        if self.crs is None:
            raise AttributeError("Missing crs")
        if inds is None:
            inds = self.node_index

        points = gv.Points(self.nodes.loc[inds].to_numpy(), crs=self.crs).opts(
            color="red", size=10
        )
        if rasterize:
            points = dynspread(rasterize_op(points))
        return points

    def plot_cells(self, rasterize=True):
        import geoviews as gv

        gv.extension("bokeh")
        from holoviews.operation.datashader import rasterize as rasterize_op

        if self.crs is None:
            raise AttributeError("Missing crs")
        points = self.plot_nodes(rasterize=False)
        tri = self.reorder_node_indices(base=0).tri
        trimesh = gv.TriMesh(
            (tri, points), kdims=["node1", "node2", "node3"], crs=self.crs
        )
        if rasterize:
            trimesh = rasterize_op(trimesh)
        return trimesh

    @cached_property
    def shapely_boundary(self):
        """
        A shapely object containing the entire boundary.
        """
        import warnings

        warnings.warn("figure out boundary vs polygon nomenclature")
        n1, n2 = zip(*self._boundary_edge_node_index_tuples)

        df = pd.concat(
            [
                pd.DataFrame(dict(x1=n1)).applymap(self.node_xy.x.to_dict().get),
                pd.DataFrame(dict(y1=n1)).applymap(self.node_xy.y.to_dict().get),
                pd.DataFrame(dict(x2=n2)).applymap(self.node_xy.x.to_dict().get),
                pd.DataFrame(dict(y2=n2)).applymap(self.node_xy.y.to_dict().get),
            ],
            axis=1,
        )

        from shapely.ops import polygonize

        polygons = list(
            polygonize(
                [
                    (n1, n2)
                    for n1, n2 in zip(
                        df[["x1", "y1"]].to_numpy().tolist(),
                        df[["x2", "y2"]].to_numpy().tolist(),
                    )
                ]
            )
        )
        areas = [l.area for l in polygons]
        # polygon that bounds the biggest area is the outer boundary, not an island
        polygon = [l for l, a in zip(polygons, areas) if a == max(areas)]
        assert len(polygon) == 1
        return polygon[0]

    @cached_property
    def _boundary_edge_node_index_tuples(self):
        """
        A list of index pairs that give node indices for each endpoint of
        a given edge
        """
        neighbors = self.cell_neighbor_cell_index
        triangles = self.cells.to_numpy()
        return [
            (triangles[i, j], triangles[i, (j + 1) % 3])
            for i, j in np.argwhere(self.cell_neighbor_cell_index.isna().to_numpy())
        ]

    def plot_node_data(self, data, name="val", rasterize_kwarg=None):
        import geoviews as gv

        gv.extension("bokeh")
        from holoviews.operation.datashader import rasterize as rasterize_op
        import datashader as dsh

        if rasterize_kwarg is None:
            rasterize_kwarg = {}
        vdims = [name] + self.node_data_dims
        df = self.nodes.copy()
        df[name] = data
        points = gv.Points(df, crs=self.crs, vdims=vdims)
        simplices = self.reorder_node_indices(base=0).tri
        trimesh = gv.TriMesh(
            (simplices, points), kdims=["node1", "node2", "node3"], crs=self.crs
        )
        return rasterize_op(
            trimesh, aggregator=dsh.mean(vdims[0]), **rasterize_kwarg
        ).opts(colorbar=True, cmap="Viridis")

    def plot_cell_data(self, data, name="val", rasterize_kwarg=None):
        import geoviews as gv

        gv.extension("bokeh")
        from holoviews.operation.datashader import rasterize as rasterize_op
        import datashader as dsh

        if rasterize_kwarg is None:
            rasterize_kwarg = {}
        vdims = [name] + self.cell_data_dims
        simplices = self.reorder_node_indices(base=0).cells.copy()
        simplices[name] = data
        points = gv.Points(self.node_xy, crs=self.crs)
        trimesh = gv.TriMesh(
            (simplices, points),
            kdims=["node1", "node2", "node3"],
            vdims=vdims,
            crs=self.crs,
        )
        return rasterize_op(
            trimesh, aggregator=dsh.mean(vdims[0]), **rasterize_kwarg
        ).opts(colorbar=True, cmap="Viridis")


class GridZ(GridBase):
    """
    TBD fix me: find better class name for this. GridInterp? or
    """

    def interpolate_to_nodes(self, x, y, data, method="linear"):
        from scipy.interpolate import griddata

        M = np.column_stack((data, x, y))
        return griddata(M[:, 1:], M[:, 0], (self.x, self.y), method=method)

    def load_emodnet(self, source, buffer_lon=0, buffer_lat=0):
        """
        Loads EMODNET data for the grid area and projected to the same CRS.
        """
        import xarray as xr

        gll = self.reproject(PlateCarree())
        lon0, lon1 = gll.x.min() - buffer_lon, gll.x.max() + buffer_lon
        lat0, lat1 = gll.y.min() - buffer_lat, gll.y.max() + buffer_lat

        def _crop(ds):
            """
            EMODNET tiles overlap by two cells on each boundary.
            """
            return ds.isel(lon=slice(2, -2), lat=slice(2, -2))

        import dask

        with dask.config.set(**{"array.slicing.split_large_chunks": True}):
            with xr.open_mfdataset(source, preprocess=_crop) as ds:
                ds = ds.sel(lon=slice(lon0, lon1), lat=slice(lat0, lat1))
        # set NaN to 0 to keep shoreline at bay (hehe...)
        ds = ds.elevation.where(~ds.elevation.isnull(), 0.0)
        df = (
            ds.to_dataframe()
            .reset_index()
            .rename(
                columns={
                    "lon": "x",
                    "lat": "y",
                    "elevation": "z",
                }
            )
        )
        xyz_transformed = self.crs.transform_points(PlateCarree(), df.x, df.y, df.z)
        df["x"], df["y"], _ = np.split(xyz_transformed, 3, axis=1)
        return df


class Grid(GridIO, GridNx, GridCutter, GridGeometry, GridPlot, GridZ):
    """
    A triangular irregular grid.

    The following
    """

    def vorticity(
        self,
        u,  #: Float[np.ndarray, "time z cell"],
        v,  #: Float[np.ndarray, "time z cell"],
    ):
        """
        This function computes the vorticity from some velocity data.

        Parameters
        ----------
        u
        v

        Returns
        -------
        vort : np.ndarray
            Horizontal vorticity (1/s) array.

        Notes
        -----
        This code was vectorized from pyfvcom's `vorticity`, which has it from PySeidon.

        """

        # Surrounding elements
        nbe = self.cell_neighbor_cell_index.fillna(0).astype(int).values
        n1 = nbe[:, 0]
        n2 = nbe[:, 1]
        n3 = nbe[:, 2]

        a1u, a2u = self.shape_coefs
        a1u = a1u[:, np.newaxis, np.newaxis, :]  # insert time, vertical dimensions
        a2u = a2u[:, np.newaxis, np.newaxis, :]  # insert time, vertical dimensions

        dvdx = (
            np.multiply(a1u[0, ...], v)
            + np.multiply(a1u[1, ...], v[..., n1])
            + np.multiply(a1u[2, ...], v[..., n2])
            + np.multiply(a1u[3, ...], v[..., n3])
        )

        dudy = (
            np.multiply(a2u[0, ...], u)
            + np.multiply(a2u[1, ...], u[..., n1])
            + np.multiply(a2u[2, ...], u[..., n2])
            + np.multiply(a2u[3, ...], u[..., n3])
        )

        vort = dvdx - dudy

        return vort
