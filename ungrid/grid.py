from warnings import warn
from functools import cached_property
import subprocess
from io import StringIO

import numpy as np
from scipy.spatial import cKDTree
import netCDF4
import cartopy.crs as ccrs
import pandas as pd
from matplotlib.tri import Triangulation


class Grid:
    """
    Represents an unstructured grid.

    Parameters
    ----------
    node_index: iterable of node indices/labels
    x, y: iterables of node x and y coordinates
    cell_index: iterable of cell indices/labels
    """

    def __init__(self, node_index, x, y, cell_index, cell_node_index,
                 obc_nodes=None, crs=ccrs.UTM(33)):
        """
        Initializes a grid. It may be preferable to use one of the factory methods
        (e.g. `.from_netcdf` or `.from_dat`).
        """
        self.crs = crs

        self.node_xy = pd.DataFrame(
            {'x': x, 'y': y},
            index=pd.Index(node_index, name='node_index'),
        )

        self.cell_node_index = pd.DataFrame(
            cell_node_index, columns=['node1', 'node2', 'node3'],
            index=pd.Index(cell_index, name='cell_index'),
        )

        self.obc_nodes = np.array(obc_nodes)

    def copy(self):
        """
        Returns a copy of itself. Used to clear cached properties.

        """
        return type(self)(
            node_index=self.node_index,
            x=self.x, y=self.y,
            cell_index=self.cell_index,
            cell_node_index=self.cell_node_index,
            obc_nodes=self.obc_nodes, crs=self.crs,
        )

    # ================= Overall grid qualifiers ==============================

    @property
    def is_valid(self):
        """
        Is the grid valid according to FVCOM standards?
        """
        return (
            not self._orphan_nodes
            and not self._orphan_cells
            # TBD: each cell must have at least two neighbor cells
        )

    @property
    def cell_orientation(self):
        """
        Whether triangles are numbered clockwise (cw) or counter-clockwise (ccw).
        """
        crossprod = self._triangle_side_cross_product
        if (crossprod > 0).all():
            return 'cw'
        elif (crossprod < 0).all():
            return 'ccw'
        else:
            return None

    def invert_cell_orientation(self):
        node2 = self.cell_node_index['node2']
        node3 = self.cell_node_index['node3']
        self.cell_node_index['node2'] = node3
        self.cell_node_index['node3'] = node2
        return self.copy()

    # =================== Load from various file formats =====================

    @classmethod
    def from_netcdf(cls, fname, varnames=None, one_based_node_index=True, **kwarg):
        """
        Default (FVCOM netcdf files):
        varnames = dict(
            x='x', y='y', node_index='node', cell_index='nele', cells='nv',
        )
        """
        if varnames is None:
            varnames = dict(
                x='x', y='y', node_index='node', cell_index='nele', cells='nv',
            )

        if one_based_node_index:
            # FVCOM index 1-based
            zero_or_one = 1
        else:
            zero_or_one = 0

        with netCDF4.Dataset(fname) as f:
            cells = f[varnames['cells']]
            if f.dimensions[varnames['cell_index']].name == cells.dimensions[0]:
                 tri = f[varnames['cells']][:, :]
            elif f.dimensions[varnames['cell_index']].name == cells.dimensions[1]:
                 tri = f[varnames['cells']][:, :].T

            return cls(
                np.arange(f.dimensions[varnames['node_index']].size) + zero_or_one,
                f[varnames['x']][:], f[varnames['y']][:],
                np.arange(f.dimensions[varnames['cell_index']].size) + zero_or_one,
                tri,
                **kwarg,
            )

    @classmethod
    def from_dat(cls, cor_dat_file, grd_dat_file, obc_dat_file=None, **kwarg):
        """
        Load from FVCOM's .dat format (consisting of three files).
        """

        with open(grd_dat_file) as f:
            name1, count1 = f.readline().strip().split('=')
            name2, count2 = f.readline().strip().split('=')
        if 'cell' in name1.lower():
            cell_number = int(count1.strip())
        elif 'cell' in name2.lower():
            cell_number = int(count2.strip())
        else:
            raise ValueError('Could not determine cell number')

        grd_simplices = pd.read_csv(
            grd_dat_file, delim_whitespace=True,
            skiprows=2, nrows=cell_number, # only read cells
            index_col=[0], names=['index', 'node1', 'node2', 'node3'], usecols=range(4),
        )

        cor = pd.read_csv(
            cor_dat_file, delim_whitespace=True,
            skiprows=1, names=['x', 'y', 'latitude'],
        )

        cor.index += 1 # FVCOM numbering starts implicitly at 1

        if obc_dat_file is not None:
            obc_nodes = pd.read_csv(
                obc_dat_file, delim_whitespace=True, skiprows=1,
                names=['index', 'node', 'type']
            ).node.to_list()
        else:
            obc_nodes = None

        return cls(
            node_index=cor.index.to_numpy(),
            x=cor.x.to_numpy(),
            y=cor.y.to_numpy(),
            cell_index=grd_simplices.index.to_numpy(),
            cell_node_index=grd_simplices.to_numpy(),
            obc_nodes=obc_nodes,
            **kwarg,
        )


    @classmethod
    def from_2dm(cls, fname, **kwarg):
        """
        Load from SMS .2dm format.
        """
        skiprows = _count_header_lines_2dm(fname)
        df = pd.read_csv(fname, skiprows=skiprows, index_col=0,
                 names=list(range(5)), usecols=list(range(5)), delimiter=' ')

        df_cells = (
            df.loc['E3T']
            .rename(columns={1: 'cell_index', 2: 'node1', 3: 'node2', 4: 'node3'})
            .reset_index(drop=True)
            .set_index('cell_index')
            .astype('int')
        )

        df_nodes = (
            df.loc['ND']
            .rename(columns={1: 'node_index', 2: 'x', 3: 'y'})
            .drop(columns=[4])
            .reset_index(drop=True)
            .set_index('node_index')
        )

        def _extract_2dm_tag(fname, tag):
            proc = subprocess.Popen(['grep', tag, fname], stdout=subprocess.PIPE)
            return proc.stdout.read().decode()

        node_strings = StringIO(_extract_2dm_tag(fname, 'NS'))
        df_obc = pd.read_csv(node_strings, index_col=0, delim_whitespace=True, header=None)
        obc_nodes = df_obc.stack().abs().to_list()

        return cls(
            node_index=df_nodes.index,
            x=df_nodes.x.to_numpy(),
            y=df_nodes.y.to_numpy(),
            cell_index=df_cells.index.to_numpy(),
            cell_node_index=df_cells.to_numpy(),
            obc_nodes=obc_nodes,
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
        tri = o.cells_dict['triangle']
        cell_len, _ = tri.shape

        return cls(
            node_index=list(range(node_len)),
            x=xyz[:, 0],
            y=xyz[:, 1],
            cell_index=list(range(cell_len)),
            cell_node_index=tri,
            obc_nodes=list(o.cells_dict['vertex'].squeeze()),
            **kwarg,
        )


    # =================== Write to various file formats ===============


    def to_2dm(self, fname):
        def _nodes_as_text(self):
            df = self.node_xy.reset_index()
            df['geotype'] = 'ND'
            df = df.reindex(['geotype', 'node_index', 'x', 'y', 'node_index'], axis=1).set_index('geotype')
            return df.to_csv(sep=' ', header=False)

        def _cells_as_text(self):
            df = self.cell_node_index.reset_index()
            df['geotype'] = 'E3T'

            df = df.reindex(['geotype', 'cell_index', 'node1', 'node2', 'node3', 'cell_index'], axis=1).set_index('geotype')
            return df.to_csv(sep=' ', header=False)

        def _obc_as_text(self):
            obc = self.obc_nodes.copy()
            obc[-1] *= -1
            df = pd.DataFrame(obc, columns=['obc'])
            df['geotype'] = 'NS'
            df = df.reindex(['geotype', 'obc'], axis=1).set_index('geotype')
            return df.to_csv(sep=' ', header=False)

        with open(fname, 'w') as f:
            f.write('MESH2D\nMESHNAME ""\n')
            f.write(_cells_as_text(self))
            f.write(_nodes_as_text(self))
            f.write(_obc_as_text(self))


    # =============== Subgrid =================================

    def get_subgrid(self, xlim, ylim):
        node_xy_trunc = self.node_xy.loc[
            self.node_xy.x.between(*xlim)
            & self.node_xy.y.between(*ylim)
        ]
        cell_node_index_trunc = self.cell_node_index[
            self.cell_node_index.isin(node_xy_trunc.index).all(axis=1)
        ]

        subgrid = type(self)(
            node_xy_trunc.index, node_xy_trunc.x, node_xy_trunc.y,
            cell_node_index_trunc.index, cell_node_index_trunc,
            # TBD: obc_nodes
        )
        subgrid._truncate_until_valid()
        return subgrid



    # =============== Indices ===================================

    @property
    def cell_node_index_zero_base(self):
        """
        Utility that returns a standin for cell_node_index using a zero-based index.

        For use in methods that do not support pandas indexing, such as matplotlib
        Triangulation.
        """
        ni = self.node_index
        tri = self.cell_node_index
        ni_new = pd.Index(list(range(len(ni))), dtype='int64', name='node_index')
        from_ni_to_new_dict = dict(zip(ni, ni_new))
        cell_node_index = tri.applymap(from_ni_to_new_dict.get)
        return cell_node_index

    # ============== Coordinates ================================

    @cached_property
    def cell_xy(self):
        # Centroid coordinates
        return self._get_centroid_coordinates()

    @cached_property
    def cell_node_x(self):
        map_dict = self.node_xy['x'].to_dict()
        return self.cell_node_index.applymap(map_dict.get)


    @cached_property
    def cell_node_y(self):
        map_dict = self.node_xy['y'].to_dict()
        return self.cell_node_index.applymap(map_dict.get)


    def reproject(self, to_crs):
        xyz = to_crs.transform_points(self.crs, self.node_xy.x, self.node_xy.y)
        self.node_xy.x = xyz[:, 0]
        self.node_xy.y = xyz[:, 1]
        self.crs = to_crs
        return self.copy()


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
        tri = self.cell_node_index_zero_base
        neighbors = Triangulation(
            self.node_xy.x, self.node_xy.y,
            triangles=tri,
        ).neighbors
        df = pd.DataFrame(neighbors, columns=['cell1', 'cell2', 'cell3'], index=self.cell_index)
        # pass back to arbitrary labels
        # Int64 is a pandas datatype that allows <NA> values for integers
        df = df.applymap(dict(enumerate(self.cell_index)).get).astype('Int64')
        return df


    @property
    def node_neighbor_cell_indices(self):
        """
        A series where each node index has an associated set of neighbor cell indices
        """
        df = self.cell_node_index
        # Series where index is node_index and content is cell_index
        df = df.stack().droplevel(1)
        # invert node_index and cell_index
        df = pd.DataFrame(df.index, index=df).sort_index()
        #
        s = df.groupby(df.index).cell_index.apply(set).rename(None)
        return s


    @property
    def node_neighbor_node_indices(self):
        """
        A series where each node index has an associated set of node cell indices
        """
        # lists of nodes contained by each cell surrounding a node
        cell_index_to_nodes_dict = {idx: r.to_list() for idx, r in self.cell_node_index.iterrows()}
        s = self.node_neighbor_cell_indices
        s = s.apply(lambda x: {ci for i in x for ci in cell_index_to_nodes_dict[i]})
        # remove the center node itself
        s = pd.Series({nodeid: surrounding_nodes-{nodeid} for nodeid, surrounding_nodes in s.items()})
        return s


    def get_nodes_in_radius(self, x, y, radius):
        """
        For x, y floats: get list of node indices
        For x, y list-like: get array of lists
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
        return idx


    def get_node_nearest(self, x0, y0):
        """
        For a point (x0, y0), return nearest node and distance to it
        """
        from scipy.spatial import cKDTree
        x, y = self.x, self.y
        n1 = np.array(list(zip([x0], [y0])))
        n2 = np.array(list(zip(x, y)))
        btree = cKDTree(n2)
        distance, index_nearest = btree.query(n1, k=1)
        assert len(index_nearest) == 1
        return self.node_index[index_nearest[0]], float(distance)


    def get_cell_nearest(self, x0, y0):
        """
        For a point (x0, y0), return nearest cell centroid (xc, yx) and distance to it
        """
        from scipy.spatial import cKDTree
        x, y = self.xc, self.yc
        n1 = np.array(list(zip([x0], [y0])))
        n2 = np.array(list(zip(x, y)))
        btree = cKDTree(n2)
        distance, index_nearest = btree.query(n1, k=1)
        assert len(index_nearest) == 1
        return self.cell_index[index_nearest[0]], float(distance)


    # ============== Grid boundary =====================================

    @property
    def node_is_boundary(self):
        # only interior nodes are surrounded by as many cells as nodes
        return (
            self.node_neighbor_cell_indices.apply(len)
            != self.node_neighbor_node_indices.apply(len)
        )


    # ================ Area computations =====================================

    @property
    def cell_area(self):
        """
        Computes the area of each cell.
        """
        crossprod = self._triangle_side_cross_product
        return 0.5 * crossprod.abs()


    def get_node_area(self, node_index):
        """
        Returns the area that belongs to a node (see FVCOM manual p.68)
        """
        neighbor_cells = self.node_neighbor_cell_indices.loc[node_index]
        return sum([
            self._get_cell_slice_area_belonging_to_node(node_index, cell_index)
            for cell_index in neighbor_cells
        ])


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

        other_nodes = [n for n in self.cell_node_index.loc[cell_index] if n!=node_index]
        xy1 = self.node_xy.loc[other_nodes[0]].to_numpy()
        xy2 = self.node_xy.loc[other_nodes[1]].to_numpy()

        xyc = self.cell_xy.loc[cell_index].to_numpy()

        return Polygon([xy0, (xy0+xy1)/2, xyc, (xy0+xy2)/2]).area


    def _total_surrounding_angle(self, node_index):
        neighbor_cells = self.get_neighbor_cells(node_index)
        return sum([
            self.opening_angle(node_index, cell_index)
            for cell_index in neighbor_cells
        ])


    def _opening_angle(self, node_index, cell_index):
        """
        Returns the opening angle of a triangle at a certain node.
        """
        other_nodes = [n for n in self.cell_node_index.loc[cell_index] if n!=node_index]
        xy0 = self.node_xy.loc[node_index].to_numpy()
        xy1 = self.node_xy.loc[other_nodes[0]].to_numpy()
        xy2 = self.node_xy.loc[other_nodes[1]].to_numpy()

        # let our node be opposite side C
        C = np.linalg.norm(xy1-xy2)
        A = np.linalg.norm(xy1-xy0)
        B = np.linalg.norm(xy2-xy0)

        # so angle c is:
        return np.arccos((A**2+B**2-C**2)/(2*A*B)) * 180/np.pi


    # ============== Shorthand accessors ============================

    @property
    def node_index(self):
        return self.node_xy.index


    @property
    def cell_index(self):
        return self.cell_node_index.index


    @property
    def x(self):
        """
        Node x-coordinate as numpy array
        """
        return self.node_xy.x.to_numpy()


    @property
    def y(self):
        """
        Node y-coordinate as numpy array
        """
        return self.node_xy.y.to_numpy()


    @property
    def xc(self):
        """
        Cell xc-coordinate as numpy array
        """
        return self.cell_xy.xc.to_numpy()


    @property
    def yc(self):
        """
        Cell y-coordinate as numpy array
        """
        return self.cell_xy.yc.to_numpy()


    @property
    def tri(self):
        """
        Legacy: Triangle simplices as numpy array
        """
        warn('Grid.tri: legacy property, do not use in new code')
        return self.cell_node_index.to_numpy()


    @property
    def node_number(self):
        return len(self.node_index)


    @property
    def cell_number(self):
        return len(self.cell_node_index)

    # ================== misc. private ==========================================


    @property
    def _triangle_side_cross_product(self):
        return (
            (self.cell_node_y.node2 - self.cell_node_y.node1)
            *
            (self.cell_node_x.node3 - self.cell_node_x.node2)
            -
            (self.cell_node_x.node2 - self.cell_node_x.node1)
            *
            (self.cell_node_y.node3 - self.cell_node_y.node2)
        )


    def _get_centroid_coordinates(self):
        """"
        Calculate centroid (i.e. average) coordinates of each cell
        """
        xc = self.cell_node_x.mean(axis=1).to_numpy()
        yc = self.cell_node_y.mean(axis=1).to_numpy()

        return pd.DataFrame({'xc': xc, 'yc': yc}, index=self.cell_index)


    def _remove_nodes(self, nodes):
        """
        Remove some nodes.

        Note
        ----
        Some cells may become orphans in the process.
        """
        self.node_xy = self.node_xy.drop(index=nodes)


    def _remove_cells(self, cells):
        """
        Remove some cells.

        Note
        ----
        Some nodes may become orphans in the process.
        """
        self.cell_node_index = self.cell_node_index.drop(index=cells)


    @property
    def _orphan_nodes(self):
        """
        Nodes that are not part of any cell.
        """
        nodes_in_cells = self.node_index.isin(self.cell_node_index.stack().unique())
        return self.node_index[~nodes_in_cells].to_list()


    @property
    def _orphan_cells(self):
        """
        Cells composed of nodes that are not part of the grid (anymore).
        """
        all_nodes_of_cell_exist = self.cell_node_index.isin(self.node_index).all(axis=1)
        return all_nodes_of_cell_exist.index[~all_nodes_of_cell_exist].to_list()


    def _truncate_until_valid(self):
        while not self.is_valid:
            self._remove_cells(self._orphan_cells)
            self._remove_nodes(self._orphan_nodes)
        return self.copy()

# Misc. utils

def _count_header_lines_2dm(fname):
    with open(fname) as f:
        ctr = 0
        while f.readline()[:3] not in ['E3T', 'ND ', 'NS ']:
            ctr += 1
    return ctr
