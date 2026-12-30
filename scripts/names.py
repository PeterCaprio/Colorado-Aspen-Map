"""Region for the area list: that of the nearest anchor (UTM 13N, km). Area names come from 03b_landforms.py."""
ANCHORS={'Pikes Peak':[(490,4288),(486,4305),(497,4283),(501,4298)],'Rampart Range':[(501,4313),(500,4326)],
'South Park rim':[(421,4355),(432,4364),(414,4345),(423,4342),(436,4358)],'Tarryall Mtns':[(462,4343),(450,4350),(451,4330),(465,4332)],
'Thirtynine Mile':[(450,4300),(459,4288),(442,4288)],'Clear Creek':[(445,4400),(456,4406),(435,4395),(448,4393)],'Boulder Creek':[(450,4423)],
'Platte River Mtns':[(438,4372),(452,4372)],'Arkansas Hills':[(417,4282),(418,4300)]}
def region(x,y): return min((((x/1000-a)**2+(y/1000-b)**2),r) for r,p in ANCHORS.items() for a,b in p)[1]
