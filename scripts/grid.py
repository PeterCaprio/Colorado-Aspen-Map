"""Common 10 m analysis grid (UTM 13N) shared by all prep scripts."""
from affine import Affine
E0,E1,N0,N1=402000,509000,4252000,4498000; RES=10
W=(E1-E0)//RES; H=(N1-N0)//RES
T=Affine(RES,0,E0,0,-RES,N1); CRS="EPSG:32613"
RAW="/home/user/Colorado-Aspen-Map/data/raw/"; PROC="/home/user/Colorado-Aspen-Map/data/proc/"
