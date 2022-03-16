from holoviews import opts
import geoviews as gv
from holoviews.operation.datashader import rasterize as rasterize_op

from .grid import Grid


class PlotGrid(Grid):

    def plot_nodes(self, rasterize=False):
        points = gv.Points(self.node_xy, crs=self.crs)
        if rasterize:
            points = rasterize_op(points)
        return points

    def plot_mesh(self, rasterize=True):
        points = self.plot_nodes()
        tri = self.cell_node_index_zero_base
        trimesh = gv.TriMesh((tri, points), kdims=['node1', 'node2', 'node3'], crs=self.crs)
        if rasterize:
            trimesh = rasterize_op(trimesh)
        return trimesh

    @property
    def _shapely_boundary(self):
        """
        A shapely object containing the entire boundary.
        """
        return self._shapely_multilinestring_from_node_index_tuples(
            self._boundary_edge_node_index_tuples,
        )


    def _shapely_multilinestring_from_node_index_tuples(self, edge_index_tuples):
        """
        A shapely object connecting a series of nodes.

        Union over all edges.
        """
        import shapely.ops

        return shapely.ops.unary_union(list(shapely.geometry.LineString([
                self.node_xy.loc[i].to_list(), self.node_xy.loc[j].to_list()
            ])
            for i, j in edge_index_tuples
        ))

    @property
    def _boundary_edge_node_index_tuples(self):
        """
        A list of index pairs that give node indices for each endpoint of
        a given edge
        """
        neighbors = self.cell_neighbor_cell_index
        triangles = self.cell_node_index.to_numpy()
        return [
            (triangles[i, j], triangles[i, (j+1)%3])
            for i, j in np.argwhere(
                self.cell_neighbor_cell_index.isna().to_numpy()
            )
        ]
