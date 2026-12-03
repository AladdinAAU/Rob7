# rob7_room_segmentation

Splits the occupancy map into rooms using LiDAR. `node.py` (`room_segmentation`) runs live, `offline.py` (`room_segment_offline`) on saved data.
`geometry.py` does the raster work, `products.py` writes the outputs. PointCloud2 and TF decoding is shared with
`rob7_sysnav_bridge.core`. Tests: `tests/rob7_room_segmentation`.
