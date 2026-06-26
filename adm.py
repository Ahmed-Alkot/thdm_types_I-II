#!/usr/bin/env python3

import sys
import numpy as np
import pickle

########################################
# The full anomalous dimension matrix. #
########################################

###########
### QCD ###
###########

# The subblocks of the full QCD anomalous dimension matrix

def ADM_q_q(Nf):
    return np.array([[-10, -1/6, 4, 4],
                     [40, 34/3, -112, -16],
                     [0, 0, -34/3 + (4*Nf)/3, 0],
                     [0, 0, 32/3, -38/3 + (4*Nf)/3]])

def ADM_w_q():
    return np.array([[0, 0, 0, 6]])

def ADM_w_w(Nf):
    return np.array([[8*Nf/3 - 8]])

def ADM_qqp_qqp():
    return np.array([[-16, 0, 0, 0, 0, -2],
                     [0, 2, 0, 0, -4/9, -5/6],
                     [0, 0, -16, 0, 0, -2],
                     [0, 0, 0, 2, -4/9, -5/6],
                     [0, -48, 0, -48, 16/3, 0],
                     [ -32/3, -20, -32/3, -20, 0, -38/3]])

def ADM_qqp_q(mqmqp,Qq,Qqp):
    # mqmqp == mq / mq'
    return np.array([[0, 0, 0, 0],
                     [0, 0, 0, 0],
                     [0, 0, 0, 0],
                     [0, 0, 0, 0],
                     [0, 0, (-48/mqmqp*Qqp)/Qq, 0],
                     [0, 0, 0, -8/mqmqp]])

def ADM_qqp_qp(mqmqp,Qq,Qqp):
    # mqmqp == mq / mq'
    return np.array([[0, 0, 0, 0],
                     [0, 0, 0, 0],
                     [0, 0, 0, 0],
                     [0, 0, 0, 0],
                     [0, 0, (-48*mqmqp*Qq)/Qqp, 0],
                     [0, 0, 0, -8*mqmqp]])

def ADM_lq_q(mlv,Ql,Qq):
    return np.array([[0, 0,            0, 0],
                     [0, 0,            0, 0],
                     [0, 0, -16*Ql/Qq*mlv, 0]])

def ADM_lq_lq():
    CF = 4/3
    return np.array([[ 0, 0,    0],
                     [ 0, 0,    0],
                     [ 0, 0, 8*CF]])

def ADM_Q_eq():
    return np.array([[0, 0, 0]])


#-----------#
# 5-flavor: #
#-----------#

# The basis is C1u, C2u, C3u, C4u,
#              C1d, C2d, C3d, C4d,
#              C1s, C2s, C3s, C4s,
#              C1c, C2c, C3c, C4c,
#              C1b, C2b, C3b, C4b,
#              Cwbo,
#              C1ud, C2ud, C1du, C2du, C3ud, C4ud,
#              C1us, C2us, C1su, C2su, C3us, C4us,
#              C1ds, C2ds, C1sd, C2sd, C3ds, C4ds,
#              C1uc, C2uc, C1cu, C2cu, C3uc, C4uc,
#              C1dc, C2dc, C1cd, C2cd, C3dc, C4dc,
#              C1sc, C2sc, C1cs, C2cs, C3sc, C4sc,
#              C1ub, C2ub, C1bu, C2bu, C3ub, C4ub,
#              C1db, C2db, C1bd, C2bd, C3db, C4db,
#              C1sb, C2sb, C1bs, C2bs, C3sb, C4sb,
#              C1cb, C2cb, C1bc, C2bc, C3cb, C4cb
#              C1eu, C1ue, C2eu,
#              C1ed, C1de, C2ed,
#              C1es, C1se, C2es,
#              C1ec, C1ce, C2ec,
#              C1eb, C1be, C2eb,
#              C1muu, C1umu, C2muu,
#              C1mud, C1dmu, C2mud,
#              C1mus, C1smu, C2mus,
#              C1tauu, C1utau, C2tauu,
#              C1taud, C1dtau, C2taud,
#              C1taus, C1stau, C2taus,
#              C5e

# 5*4 + 1 + 10*6 + 5*3 + 2*3*3 + 1 = 115

# The structure of the ADM is
#
# ((u->u,4,4,4,4,1,6,6,6,6,6,6,6,6,6,6,3,3,3,3,3,3,3,3,3,3,3,1),
#  (4,d->d,4,4,4,1,6,6,6,6,6,6,6,6,6,6,3,3,3,3,3,3,3,3,3,3,3,1),
#  (4,4,s->s,4,4,1,6,6,6,6,6,6,6,6,6,6,3,3,3,3,3,3,3,3,3,3,3,1),
#  (4,4,4,c->c,4,1,6,6,6,6,6,6,6,6,6,6,3,3,3,3,3,3,3,3,3,3,3,1),
#  (4,4,4,4,b->b,1,6,6,6,6,6,6,6,6,6,6,3,3,3,3,3,3,3,3,3,3,3,1),
#  (w->u,w->d,w->s,w->c,w->b,w->w,6,6,6,6,6,6,6,6,6,6,3,3,3,3,3,3,3,3,3,3,3,1),
#  (ud->u,ud->d,4,4,4,1,ud->ud,6,6,6,6,6,6,6,6,6,3,3,3,3,3,3,3,3,3,3,3,1),
#  (us->u,4,us->s,4,4,1,6,us->us,6,6,6,6,6,6,6,6,3,3,3,3,3,3,3,3,3,3,3,1),
#  (4,ds->d,ds->s,4,4,1,6,6,ds->ds,6,6,6,6,6,6,6,3,3,3,3,3,3,3,3,3,3,3,1),
#  (uc->u,4,4,uc->c,4,1,6,6,6,uc->uc,6,6,6,6,6,6,3,3,3,3,3,3,3,3,3,3,3,1),
#  (4,dc->d,4,dc->c,4,1,6,6,6,6,dc->dc,6,6,6,6,6,3,3,3,3,3,3,3,3,3,3,3,1),
#  (4,4,sc->s,sc->c,4,1,6,6,6,6,6,sc->sc,6,6,6,6,3,3,3,3,3,3,3,3,3,3,3,1),
#  (ub->u,4,4,4,ub->b,1,6,6,6,6,6,6,ub->ub,6,6,6,3,3,3,3,3,3,3,3,3,3,3,1),
#  (4,db->d,4,4,db->b,1,6,6,6,6,6,6,6,db->db,6,6,3,3,3,3,3,3,3,3,3,3,3,1),
#  (4,4,sb->s,4,sb->b,1,6,6,6,6,6,6,6,6,sb->sb,6,3,3,3,3,3,3,3,3,3,3,3,1),
#  (4,4,4,cb->c,cb->b,1,6,6,6,6,6,6,6,6,6,cb->cb,3,3,3,3,3,3,3,3,3,3,3,1),
#  (eu->u,4,4,4,4,1,6,6,6,6,6,6,6,6,6,6,eu->eu,3,3,3,3,3,3,3,3,3,3,1),
#  (4,ed->d,4,4,4,1,6,6,6,6,6,6,6,6,6,6,3,ed->ed,3,3,3,3,3,3,3,3,3,1),
#  (4,4,es->s,4,4,1,6,6,6,6,6,6,6,6,6,6,3,3,es->es,3,3,3,3,3,3,3,3,1),
#  (4,4,4,ec->c,4,1,6,6,6,6,6,6,6,6,6,6,3,3,3,ec->ec,3,3,3,3,3,3,3,1),
#  (4,4,4,4,eb->b,1,6,6,6,6,6,6,6,6,6,6,3,3,3,3,eb->eb,3,3,3,3,3,3,1),
#  (muu->u,4,4,4,4,1,6,6,6,6,6,6,6,6,6,6,3,3,3,3,3,muu->muu,3,3,3,3,3,1),
#  (4,mud->d,4,4,4,1,6,6,6,6,6,6,6,6,6,6,3,3,3,3,3,3,mud->mud,3,3,3,3,1),
#  (4,4,mus->s,4,4,1,6,6,6,6,6,6,6,6,6,6,3,3,3,3,3,3,3,mus->mus,3,3,3,1),
#  (tauu->u,4,4,4,4,1,6,6,6,6,6,6,6,6,6,6,3,3,3,3,3,3,3,3,tauu->tauu,3,3,1),
#  (4,taud->d,4,4,4,1,6,6,6,6,6,6,6,6,6,6,3,3,3,3,3,3,3,3,3,taud->taud,3,1),
#  (4,4,taus->s,4,4,1,6,6,6,6,6,6,6,6,6,6,3,3,3,3,3,3,3,3,3,3,taus->taus,1),
#  (4,4,4,4,4,1,6,6,6,6,6,6,6,6,6,6,5e->eu,5e->ed,5e->es,5e->ec,5e->eb,3,3,3,3,3,3,5e->5e))

# The structure of the ADM, with entries summed, is
#
# ((u->u,111),
#  (4,d->d,107),
#  (8,s->s,103),
#  (12,c->c,96),
#  (16,b->b,95),
#  (w->u,w->d,w->s,w->c,w->b,w->w,94),
#  (ud->u,ud->d,13,ud->ud,88),
#  (us->u,4,us->s,15,us->us,82),
#  (4,ds->d,ds->s,21,ds->ds,76),
#  (uc->u,8,uc->c,23,uc->uc,72),
#  (4,dc->d,4,dc->c,29,dc->dc,66),
#  (8,sc->s,sc->c,35,sc->sc,58),
#  (ub->u,12,ub->b,37,ub->ub,52),
#  (4,db->d,8,db->b,43,db->db,46),
#  (8,sb->s,4,sb->b,49,sb->sb,40),
#  (12,cb->c,cb->b,55,cb->cb,36),
#  (eu->u,77,eu->eu,31),
#  (4,ed->d,76,ed->ed,28),
#  (8,es->s,75,es->es,25),
#  (12,ec->c,74,ec->ec,22),
#  (16,eb->b,73,eb->eb,19),
#  (muu->u,92,muu->muu,16),
#  (4,mud->d,91,mud->mud,13),
#  (8,mus->s,90,mus->mus,10),
#  (tauu->u,101,tauu->tauu,7),
#  (4,taud->d,100,taud->taud,4),
#  (8,taus->s,99,taus->taus,1),
#  (81,5e->eu,5e->ed,5e->es,5e->ec,5e->eb,18,5e->5e))

def ADM_5(mu,md,ms,mc,mb,me,mmu,mtau,vev,Qu,Qd,Qe):
    return np.vstack((\
              np.hstack(( ADM_q_q(5), np.zeros((4, 111)) )),\
              np.hstack(( np.zeros((4, 4)),  ADM_q_q(5), np.zeros((4, 107)) )),\
              np.hstack(( np.zeros((4, 8)),  ADM_q_q(5), np.zeros((4, 103)) )),\
              np.hstack(( np.zeros((4, 12)), ADM_q_q(5), np.zeros((4, 99)) )),\
              np.hstack(( np.zeros((4, 16)), ADM_q_q(5), np.zeros((4, 95)) )),\
              np.hstack(( ADM_w_q(), ADM_w_q(), ADM_w_q(), ADM_w_q(), ADM_w_q(),\
                          ADM_w_w(5), np.zeros((1, 94)) )),\
              np.hstack(( ADM_qqp_q(mu/md, Qu, Qd),\
                          ADM_qqp_qp(mu/md, Qu, Qd),\
                          np.zeros((6, 13)), ADM_qqp_qqp(), np.zeros((6, 88)) )),\
              np.hstack(( ADM_qqp_q(mu/ms, Qu, Qd),\
                          np.zeros((6, 4)),\
                          ADM_qqp_qp(mu/ms, Qu, Qd),\
                          np.zeros((6, 15)), ADM_qqp_qqp(), np.zeros((6, 82)) )),\
              np.hstack(( np.zeros((6, 4)),\
                          ADM_qqp_q(md/ms, Qd, Qd),\
                          ADM_qqp_qp(md/ms, Qd, Qd),\
                          np.zeros((6, 21)), ADM_qqp_qqp(), np.zeros((6, 76)) )),\
              np.hstack(( ADM_qqp_q(mu/mc, Qu, Qu),\
                          np.zeros((6, 8)),\
                          ADM_qqp_qp(mu/mc, Qu, Qu),\
                          np.zeros((6,23)), ADM_qqp_qqp(), np.zeros((6, 70)) )),\
              np.hstack(( np.zeros((6, 4)),\
                          ADM_qqp_q(md/mc, Qd, Qu),\
                          np.zeros((6, 4)),\
                          ADM_qqp_qp(md/mc, Qd, Qu),\
                          np.zeros((6, 29)), ADM_qqp_qqp(), np.zeros((6, 64)) )),\
              np.hstack(( np.zeros((6, 8)),\
                          ADM_qqp_q(ms/mc, Qd, Qu),\
                          ADM_qqp_qp(ms/mc, Qd, Qu),\
                          np.zeros((6, 35)), ADM_qqp_qqp(), np.zeros((6, 58)) )),\
              np.hstack(( ADM_qqp_q(mu/mb, Qu, Qd),\
                          np.zeros((6, 12)),\
                          ADM_qqp_qp(mu/mb, Qu, Qd),\
                          np.zeros((6, 37)), ADM_qqp_qqp(), np.zeros((6, 52)) )),\
              np.hstack(( np.zeros((6, 4)),\
                          ADM_qqp_q(md/mb, Qd, Qd),\
                          np.zeros((6, 8)),\
                          ADM_qqp_qp(md/mb, Qd, Qd),\
                          np.zeros((6, 43)), ADM_qqp_qqp(), np.zeros((6, 46)) )),\
              np.hstack(( np.zeros((6, 8)),\
                          ADM_qqp_q(ms/mb, Qd, Qd),\
                          np.zeros((6, 4)),\
                          ADM_qqp_qp(ms/mb, Qd, Qd),\
                          np.zeros((6, 49)), ADM_qqp_qqp(), np.zeros((6, 40)) )),\
              np.hstack(( np.zeros((6, 12)),\
                          ADM_qqp_q(mc/mb, Qu, Qd),\
                          ADM_qqp_qp(mc/mb, Qu, Qd),\
                          np.zeros((6, 55)), ADM_qqp_qqp(), np.zeros((6, 34)) )),\
              np.hstack(( ADM_lq_q(me/vev,Qe,Qu), np.zeros((3, 77)),\
                          ADM_lq_lq(), np.zeros((3, 31)) )),\
              np.hstack(( np.zeros((3, 4)), ADM_lq_q(me/vev,Qe,Qd),\
                          np.zeros((3, 76)), ADM_lq_lq(), np.zeros((3, 28)) )),\
              np.hstack(( np.zeros((3, 8)), ADM_lq_q(me/vev,Qe,Qd),\
                          np.zeros((3, 75)), ADM_lq_lq(), np.zeros((3, 25)) )),\
              np.hstack(( np.zeros((3, 12)), ADM_lq_q(me/vev,Qe,Qu),\
                          np.zeros((3, 74)), ADM_lq_lq(), np.zeros((3, 22)) )),\
              np.hstack(( np.zeros((3, 16)), ADM_lq_q(me/vev,Qe,Qd),\
                          np.zeros((3, 73)), ADM_lq_lq(), np.zeros((3, 19)) )),\
              np.hstack(( ADM_lq_q(mmu/vev,Qe,Qu), np.zeros((3, 92)),\
                          ADM_lq_lq(), np.zeros((3, 16)) )),\
              np.hstack(( np.zeros((3, 4)), ADM_lq_q(mmu/vev,Qe,Qd),\
                          np.zeros((3, 91)), ADM_lq_lq(), np.zeros((3, 13)) )),\
              np.hstack(( np.zeros((3, 8)), ADM_lq_q(mmu/vev,Qe,Qd),\
                          np.zeros((3, 90)), ADM_lq_lq(), np.zeros((3, 10)) )),\
              np.hstack(( ADM_lq_q(mtau/vev,Qe,Qu), np.zeros((3, 101)),\
                          ADM_lq_lq(), np.zeros((3, 7)) )),\
              np.hstack(( np.zeros((3, 4)), ADM_lq_q(mtau/vev,Qe,Qd),\
                          np.zeros((3, 100)), ADM_lq_lq(), np.zeros((3, 4)) )),\
              np.hstack(( np.zeros((3, 8)), ADM_lq_q(mtau/vev,Qe,Qd),\
                          np.zeros((3, 99)), ADM_lq_lq(), np.zeros((3, 1)) )),\
              np.hstack(( np.zeros((1, 81)), ADM_Q_eq(), ADM_Q_eq(), ADM_Q_eq(),\
                          ADM_Q_eq(), ADM_Q_eq(), np.zeros((1, 19)) )) ))


#-----------#
# 4-flavor: #
#-----------#

# The basis is C1u, C2u, C3u, C4u,
#              C1d, C2d, C3d, C4d,
#              C1s, C2s, C3s, C4s,
#              C1c, C2c, C3c, C4c,
#              Cwbo,
#              C1ud, C2ud, C1du, C2du, C3ud, C4ud,
#              C1us, C2us, C1su, C2su, C3us, C4us,
#              C1ds, C2ds, C1sd, C2sd, C3ds, C4ds,
#              C1uc, C2uc, C1cu, C2cu, C3uc, C4uc,
#              C1dc, C2dc, C1cd, C2cd, C3dc, C4dc,
#              C1sc, C2sc, C1cs, C2cs, C3sc, C4sc,
#              C1eu, C1ue, C2eu,
#              C1ed, C1de, C2ed,
#              C1es, C1se, C2es,
#              C1ec, C1ce, C2ec,
#              C1muu, C1umu, C2muu,
#              C1mud, C1dmu, C2mud,
#              C1mus, C1smu, C2mus,
#              C1tauu, C1utau, C2tauu,
#              C1taud, C1dtau, C2taud,
#              C1taus, C1stau, C2taus,
#              C5e

# 4*4 + 1 + 6*6 + 4*3 + 2*3*3 + 1 = 84

# The structure of the ADM is
#
# ((u->u,4,4,4,1,6,6,6,6,6,6,3,3,3,3,3,3,3,3,3,3,1),
#  (4,d->d,4,4,1,6,6,6,6,6,6,3,3,3,3,3,3,3,3,3,3,1),
#  (4,4,s->s,4,1,6,6,6,6,6,6,3,3,3,3,3,3,3,3,3,3,1),
#  (4,4,4,c->c,1,6,6,6,6,6,6,3,3,3,3,3,3,3,3,3,3,1),
#  (w->u,w->d,w->s,w->c,w->w,6,6,6,6,6,6,3,3,3,3,3,3,3,3,3,3,1),
#  (ud->u,ud->d,4,4,1,ud->ud,6,6,6,6,6,3,3,3,3,3,3,3,3,3,3,1),
#  (us->u,4,us->s,4,1,6,us->us,6,6,6,6,3,3,3,3,3,3,3,3,3,3,1),
#  (4,ds->d,ds->s,4,1,6,6,ds->ds,6,6,6,3,3,3,3,3,3,3,3,3,3,1),
#  (uc->u,4,4,uc->c,1,6,6,6,uc->uc,6,6,3,3,3,3,3,3,3,3,3,3,1),
#  (4,dc->d,4,dc->c,1,6,6,6,6,dc->dc,6,3,3,3,3,3,3,3,3,3,3,1),
#  (4,4,sc->s,sc->c,1,6,6,6,6,6,sc->sc,3,3,3,3,3,3,3,3,3,3,1),
#  (eu->u,4,4,4,1,6,6,6,6,6,6,eu->eu,3,3,3,3,3,3,3,3,3,1),
#  (4,ed->d,4,4,1,6,6,6,6,6,6,3,ed->ed,3,3,3,3,3,3,3,3,1),
#  (4,4,es->s,4,1,6,6,6,6,6,6,3,3,es->es,3,3,3,3,3,3,3,1),
#  (4,4,4,ec->s,1,6,6,6,6,6,6,3,3,3,ec->ec,3,3,3,3,3,3,1),
#  (muu->u,4,4,4,1,6,6,6,6,6,6,3,3,3,3,muu->muu,3,3,3,3,3,1),
#  (4,mud->d,4,4,1,6,6,6,6,6,6,3,3,3,3,3,mud->mud,3,3,3,3,1),
#  (4,4,mus->s,4,1,6,6,6,6,6,6,3,3,3,3,3,3,mus->mus,3,3,3,1),
#  (tauu->u,4,4,4,1,6,6,6,6,6,6,3,3,3,3,3,3,3,tauu->tauu,3,3,1),
#  (4,taud->d,4,4,1,6,6,6,6,6,6,3,3,3,3,3,3,3,3,taud->taud,3,1),
#  (4,4,taus->s,4,1,6,6,6,6,6,6,3,3,3,3,3,3,3,3,3,taus->taus,1),
#  (4,4,4,4,1,6,6,6,6,6,6,5e->eu,5e->ed,5e->es,5e->ec,5e->eb,3,3,3,3,3,3,5e->5e))


# The structure of the ADM, with entries summed, is
#
# ((u->u,80),
#  (4,d->d,76),
#  (8,s->s,72),
#  (12,c->c,68),
#  (w->u,w->d,w->s,w->c,w->w,67),
#  (ud->u,ud->d,9,ud->ud,61),
#  (us->u,4,us->s,11,us->us,55),
#  (4,ds->d,ds->s,17,ds->ds,49),
#  (uc->u,8,uc->c,19,uc->uc,43),
#  (4,dc->d,4,dc->c,25,dc->dc,37),
#  (8,sc->s,sc->c,31,sc->sc,31),
#  (eu->u,49,eu->eu,28),
#  (4,ed->d,48,ed->ed,25),
#  (8,es->s,47,es->es,22),
#  (12,es->s,46,es->es,19),
#  (muu->u,61,muu->muu,16),
#  (4,mud->d,60,mud->mud,13),
#  (8,mus->s,59,mus->mus,10),
#  (tauu->u,70,tauu->tauu,7),
#  (4,taud->d,69,taud->taud,4),
#  (8,taus->s,68,taus->taus,1),
#  (53,5e->eu,5e->ed,5e->es,5e->ec,18,5e->5e))


def ADM_4(mu,md,ms,mc,me,mmu,mtau,vev,Qu,Qd,Qe):
    return np.vstack((\
              np.hstack(( ADM_q_q(4), np.zeros((4, 80)) )),\
              np.hstack(( np.zeros((4, 4)),  ADM_q_q(4), np.zeros((4, 76)) )),\
              np.hstack(( np.zeros((4, 8)),  ADM_q_q(4), np.zeros((4, 72)) )),\
              np.hstack(( np.zeros((4, 12)), ADM_q_q(4), np.zeros((4, 68)) )),\
              np.hstack(( ADM_w_q(), ADM_w_q(), ADM_w_q(), ADM_w_q(),\
                          ADM_w_w(4), np.zeros((1, 67)) )),\
              np.hstack(( ADM_qqp_q(mu/md, Qu, Qd),\
                          ADM_qqp_qp(mu/md, Qu, Qd),\
                          np.zeros((6, 9)), ADM_qqp_qqp(), np.zeros((6, 61)) )),\
              np.hstack(( ADM_qqp_q(mu/ms, Qu, Qd),\
                          np.zeros((6, 4)),\
                          ADM_qqp_qp(mu/ms, Qu, Qd),\
                          np.zeros((6, 11)), ADM_qqp_qqp(), np.zeros((6, 55)) )),\
              np.hstack(( np.zeros((6, 4)),\
                          ADM_qqp_q(md/ms, Qd, Qd),\
                          ADM_qqp_qp(md/ms, Qd, Qd),\
                          np.zeros((6, 17)), ADM_qqp_qqp(), np.zeros((6, 49)) )),\
              np.hstack(( ADM_qqp_q(mu/mc, Qu, Qu),\
                          np.zeros((6, 8)),\
                          ADM_qqp_qp(mu/mc, Qu, Qu),\
                          np.zeros((6,19)), ADM_qqp_qqp(), np.zeros((6, 43)) )),\
              np.hstack(( np.zeros((6, 4)),\
                          ADM_qqp_q(md/mc, Qd, Qu),\
                          np.zeros((6, 4)),\
                          ADM_qqp_qp(md/mc, Qd, Qu),\
                          np.zeros((6, 25)), ADM_qqp_qqp(), np.zeros((6, 37)) )),\
              np.hstack(( np.zeros((6, 8)),\
                          ADM_qqp_q(ms/mc, Qd, Qu),\
                          ADM_qqp_qp(ms/mc, Qd, Qu),\
                          np.zeros((6, 31)), ADM_qqp_qqp(), np.zeros((6, 31)) )),\
              np.hstack(( ADM_lq_q(me/vev,Qe,Qu), np.zeros((3, 49)),\
                          ADM_lq_lq(), np.zeros((3, 28)) )),\
              np.hstack(( np.zeros((3, 4)), ADM_lq_q(me/vev,Qe,Qd),\
                          np.zeros((3, 48)), ADM_lq_lq(), np.zeros((3, 25)) )),\
              np.hstack(( np.zeros((3, 8)), ADM_lq_q(me/vev,Qe,Qd),\
                          np.zeros((3, 47)), ADM_lq_lq(), np.zeros((3, 22)) )),\
              np.hstack(( np.zeros((3, 12)), ADM_lq_q(me/vev,Qe,Qu),\
                          np.zeros((3, 46)), ADM_lq_lq(), np.zeros((3, 19)) )),\
              np.hstack(( ADM_lq_q(mmu/vev,Qe,Qu), np.zeros((3, 61)),\
                          ADM_lq_lq(), np.zeros((3, 16)) )),\
              np.hstack(( np.zeros((3, 4)), ADM_lq_q(mmu/vev,Qe,Qd),\
                          np.zeros((3, 60)), ADM_lq_lq(), np.zeros((3, 13)) )),\
              np.hstack(( np.zeros((3, 8)), ADM_lq_q(mmu/vev,Qe,Qd),\
                          np.zeros((3, 59)), ADM_lq_lq(), np.zeros((3, 10)) )),\
              np.hstack(( ADM_lq_q(mtau/vev,Qe,Qu), np.zeros((3, 70)),\
                          ADM_lq_lq(), np.zeros((3, 7)) )),\
              np.hstack(( np.zeros((3, 4)), ADM_lq_q(mtau/vev,Qe,Qd),\
                          np.zeros((3, 69)), ADM_lq_lq(), np.zeros((3, 4)) )),\
              np.hstack(( np.zeros((3, 8)), ADM_lq_q(mtau/vev,Qe,Qd),\
                          np.zeros((3, 68)), ADM_lq_lq(), np.zeros((3, 1)) )),\
              np.hstack(( np.zeros((1, 53)), ADM_Q_eq(), ADM_Q_eq(), ADM_Q_eq(),\
                          ADM_Q_eq(), np.zeros((1, 19)) )) ))


#-----------#
# 3-flavor: #
#-----------#

# The basis is C1u, C2u, C3u, C4u,
#              C1d, C2d, C3d, C4d,
#              C1s, C2s, C3s, C4s,
#              Cwbo,
#              C1ud, C2ud, C1du, C2du, C3ud, C4ud,
#              C1us, C2us, C1su, C2su, C3us, C4us,
#              C1ds, C2ds, C1sd, C2sd, C3ds, C4ds,
#              C1eu, C1ue, C2eu,
#              C1ed, C1de, C2ed,
#              C1es, C1se, C2es,
#              C1muu, C1umu, C2muu,
#              C1mud, C1dmu, C2mud,
#              C1mus, C1smu, C2mus,
#              C1tauu, C1utau, C2tauu,
#              C1taud, C1dtau, C2taud,
#              C1taus, C1stau, C2taus,
#              C5e

# 3*4 + 1 + 3*6 + 3*3*3 + 1 = 59

# The structure of the ADM is
#
# ((u->u,4,4,1,6,6,6,3,3,3,3,3,3,3,3,3,1),
#  (4,d->d,4,1,6,6,6,3,3,3,3,3,3,3,3,3,1),
#  (4,4,s->s,1,6,6,6,3,3,3,3,3,3,3,3,3,1),
#  (w->u,w->d,w->s,w->w,6,6,6,3,3,3,3,3,3,3,3,3,1),
#  (ud->u,ud->d,4,1,ud->ud,6,6,3,3,3,3,3,3,3,3,3,1),
#  (us->u,4,us->s,1,6,us->us,6,3,3,3,3,3,3,3,3,3,1),
#  (4,ds->d,ds->s,1,6,6,ds->ds,3,3,3,3,3,3,3,3,3,1),
#  (eu->u,4,4,1,6,6,6,eu->eu,3,3,3,3,3,3,3,3,1),
#  (4,ed->d,4,1,6,6,6,3,ed->ed,3,3,3,3,3,3,3,1),
#  (4,4,es->s,1,6,6,6,3,3,es->es,3,3,3,3,3,3,1),
#  (muu->u,4,4,1,6,6,6,3,3,3,muu->muu,3,3,3,3,3,1),
#  (4,mud->d,4,1,6,6,6,3,3,3,3,mud->mud,3,3,3,3,1),
#  (4,4,mus->s,1,6,6,6,3,3,3,3,3,mus->mus,3,3,3,1),
#  (tauu->u,4,4,1,6,6,6,3,3,3,3,3,3,tauu->tauu,3,3,1),
#  (4,taud->d,4,1,6,6,6,3,3,3,3,3,3,3,taud->taud,3,1),
#  (4,4,taus->s,1,6,6,6,3,3,3,3,3,3,3,3,taus->taus,1),
#  (4,4,4,1,6,6,6,5e->eu,5e->ed,5e->es,3,3,3,3,3,3,5e->5e))


# The structure of the ADM, with entries summed, is
#
# ((u->u,55),
#  (4,d->d,51),
#  (8,s->s,47),
#  (w->u,w->d,w->s,w->w,46),
#  (ud->u,ud->d,5,ud->ud,40),
#  (us->u,4,us->s,7,us->us,34),
#  (4,ds->d,ds->s,13,ds->ds,28),
#  (eu->u,27,eu->eu,25),
#  (4,ed->d,26,ed->ed,22),
#  (8,es->s,25,es->es,19),
#  (muu->u,36,muu->muu,16),
#  (4,mud->d,35,mud->mud,13),
#  (8,mus->s,34,mus->mus,10),
#  (tauu->u,45,tauu->tauu,3+3+1),
#  (4,taud->d,44,taud->taud,3+1),
#  (8,taus->s,43,taus->taus,1),
#  (31,5e->eu,5e->ed,5e->es,18,5e->5e))



def ADM_3(mu,md,ms,me,mmu,mtau,vev,Qu,Qd,Qe):
    return np.vstack((\
              np.hstack(( ADM_q_q(3), np.zeros((4, 55)) )),\
              np.hstack(( np.zeros((4, 4)),  ADM_q_q(3), np.zeros((4, 51)) )),\
              np.hstack(( np.zeros((4, 8)),  ADM_q_q(3), np.zeros((4, 47)) )),\
              np.hstack(( ADM_w_q(), ADM_w_q(), ADM_w_q(),\
                          ADM_w_w(3), np.zeros((1, 46)) )),\
              np.hstack(( ADM_qqp_q(mu/md, Qu, Qd),\
                          ADM_qqp_qp(mu/md, Qu, Qd),\
                          np.zeros((6, 5)), ADM_qqp_qqp(), np.zeros((6, 40)) )),\
              np.hstack(( ADM_qqp_q(mu/ms, Qu, Qd),\
                          np.zeros((6, 4)),\
                          ADM_qqp_qp(mu/ms, Qu, Qd),\
                          np.zeros((6, 7)), ADM_qqp_qqp(), np.zeros((6, 34)) )),\
              np.hstack(( np.zeros((6, 4)),\
                          ADM_qqp_q(md/ms, Qd, Qd),\
                          ADM_qqp_qp(md/ms, Qd, Qd),\
                          np.zeros((6, 13)), ADM_qqp_qqp(), np.zeros((6, 28)) )),\
              np.hstack(( ADM_lq_q(me/vev,Qe,Qu), np.zeros((3, 27)),\
                          ADM_lq_lq(), np.zeros((3, 25)) )),\
              np.hstack(( np.zeros((3, 4)), ADM_lq_q(me/vev,Qe,Qd),\
                          np.zeros((3, 26)), ADM_lq_lq(), np.zeros((3, 22)) )),\
              np.hstack(( np.zeros((3, 8)), ADM_lq_q(me/vev,Qe,Qd),\
                          np.zeros((3, 25)), ADM_lq_lq(), np.zeros((3, 19)) )),\
              np.hstack(( ADM_lq_q(mmu/vev,Qe,Qu), np.zeros((3, 36)),\
                          ADM_lq_lq(), np.zeros((3, 16)) )),\
              np.hstack(( np.zeros((3, 4)), ADM_lq_q(mmu/vev,Qe,Qd),\
                          np.zeros((3, 35)), ADM_lq_lq(), np.zeros((3, 13)) )),\
              np.hstack(( np.zeros((3, 8)), ADM_lq_q(mmu/vev,Qe,Qd),\
                          np.zeros((3, 34)), ADM_lq_lq(), np.zeros((3, 10)) )),\
              np.hstack(( ADM_lq_q(mtau/vev,Qe,Qu), np.zeros((3, 45)),\
                          ADM_lq_lq(), np.zeros((3, 7)) )),\
              np.hstack(( np.zeros((3, 4)), ADM_lq_q(mtau/vev,Qe,Qd),\
                          np.zeros((3, 44)), ADM_lq_lq(), np.zeros((3, 4)) )),\
              np.hstack(( np.zeros((3, 8)), ADM_lq_q(mtau/vev,Qe,Qd),\
                          np.zeros((3, 43)), ADM_lq_lq(), np.zeros((3, 1)) )),\
              np.hstack(( np.zeros((1, 31)), ADM_Q_eq(), ADM_Q_eq(), ADM_Q_eq(),\
                          np.zeros((1, 19)) )) ))


###########
### QED ###
###########

# The subblocks of the full QCD anomalous dimension matrix

# Note that, as opposed to QCD, this is not the complete ADM.
# Some entries that are not needed are missing and set to zero.
# (E.g. QED self mixing of dipole operators.)

def ADM_QED_q_q():
    return np.array([[0, 0, 0, 0],
                     [0, 0, 0, 0],
                     [0, 0, 0, 0],
                     [0, 0, 0, 0]])

def ADM_QED_w_q():
    return np.array([[0, 0, 0, 0]])

def ADM_QED_w_w():
    return np.array([[0]])

def ADM_QED_qqp_qqp(Qq, Qqp):
    return np.array([[0, 0, 0, 0, -2*Qq*Qqp, 0],
                     [0, 0, 0, 0, 0, 0],
                     [0, 0, 0, 0, -2*Qq*Qqp, 0],
                     [0, 0, 0, 0, 0, 0],
                     [0, 0, 0, 0, 0, 0],
                     [0, 0, 0, 0, 0, 0]])

def ADM_QED_qqp_q():
    # mqpmq == mq' / mq
    return np.array([[0, 0, 0, 0],
                     [0, 0, 0, 0],
                     [0, 0, 0, 0],
                     [0, 0, 0, 0],
                     [0, 0, 0, 0],
                     [0, 0, 0, 0]])

def ADM_QED_qqp_qp():
    # mqpmq == mq' / mq
    return np.array([[0, 0, 0, 0],
                     [0, 0, 0, 0],
                     [0, 0, 0, 0],
                     [0, 0, 0, 0],
                     [0, 0, 0, 0],
                     [0, 0, 0, 0]])

def ADM_QED_lq_q():
    return np.array([[0, 0, 0, 0],
                     [0, 0, 0, 0],
                     [0, 0, 0, 0]])

def ADM_QED_lq_lq(Qq):
    CF = 4/3
    return np.array([[ 0, 0, 2*Qq],
                     [ 0, 0, 2*Qq],
                     [ 0, 0, 0]])

def ADM_QED_Q_eq():
    return np.array([[0, 0, 0]])


#-----------#
# 5-flavor: #
#-----------#

def ADM_QED_5(Qu,Qd):
    return np.vstack((\
              np.hstack(( ADM_QED_q_q(), np.zeros((4, 111)) )),\
              np.hstack(( np.zeros((4, 4)),  ADM_QED_q_q(), np.zeros((4, 107)) )),\
              np.hstack(( np.zeros((4, 8)),  ADM_QED_q_q(), np.zeros((4, 103)) )),\
              np.hstack(( np.zeros((4, 12)), ADM_QED_q_q(), np.zeros((4, 99)) )),\
              np.hstack(( np.zeros((4, 16)), ADM_QED_q_q(), np.zeros((4, 95)) )),\
              np.hstack(( ADM_QED_w_q(), ADM_QED_w_q(), ADM_QED_w_q(),\
                          ADM_QED_w_q(), ADM_QED_w_q(),\
                          ADM_QED_w_w(), np.zeros((1, 94)) )),\
              np.hstack(( ADM_QED_qqp_q(),\
                          ADM_QED_qqp_qp(),\
                          np.zeros((6, 13)), ADM_QED_qqp_qqp(Qu,Qd), np.zeros((6, 88)) )),\
              np.hstack(( ADM_QED_qqp_q(),\
                          np.zeros((6, 4)),\
                          ADM_QED_qqp_qp(),\
                          np.zeros((6, 15)), ADM_QED_qqp_qqp(Qu,Qd), np.zeros((6, 82)) )),\
              np.hstack(( np.zeros((6, 4)),\
                          ADM_QED_qqp_q(),\
                          ADM_QED_qqp_qp(),\
                          np.zeros((6, 21)), ADM_QED_qqp_qqp(Qd, Qd), np.zeros((6, 76)) )),\
              np.hstack(( ADM_QED_qqp_q(),\
                          np.zeros((6, 8)),\
                          ADM_QED_qqp_qp(),\
                          np.zeros((6,23)), ADM_QED_qqp_qqp(Qu, Qu), np.zeros((6, 70)) )),\
              np.hstack(( np.zeros((6, 4)),\
                          ADM_QED_qqp_q(),\
                          np.zeros((6, 4)),\
                          ADM_QED_qqp_qp(),\
                          np.zeros((6, 29)), ADM_QED_qqp_qqp(Qd, Qu), np.zeros((6, 64)) )),\
              np.hstack(( np.zeros((6, 8)),\
                          ADM_QED_qqp_q(),\
                          ADM_QED_qqp_qp(),\
                          np.zeros((6, 35)), ADM_QED_qqp_qqp(Qd, Qu), np.zeros((6, 58)) )),\
              np.hstack(( ADM_QED_qqp_q(),\
                          np.zeros((6, 12)),\
                          ADM_QED_qqp_qp(),\
                          np.zeros((6, 37)), ADM_QED_qqp_qqp(Qu, Qd), np.zeros((6, 52)) )),\
              np.hstack(( np.zeros((6, 4)),\
                          ADM_QED_qqp_q(),\
                          np.zeros((6, 8)),\
                          ADM_QED_qqp_qp(),\
                          np.zeros((6, 43)), ADM_QED_qqp_qqp(Qd, Qd), np.zeros((6, 46)) )),\
              np.hstack(( np.zeros((6, 8)),\
                          ADM_QED_qqp_q(),\
                          np.zeros((6, 4)),\
                          ADM_QED_qqp_qp(),\
                          np.zeros((6, 49)), ADM_QED_qqp_qqp(Qd, Qd), np.zeros((6, 40)) )),\
              np.hstack(( np.zeros((6, 12)),\
                          ADM_QED_qqp_q(),\
                          ADM_QED_qqp_qp(),\
                          np.zeros((6, 55)), ADM_QED_qqp_qqp(Qu, Qd), np.zeros((6, 34)) )),\
              np.hstack(( ADM_QED_lq_q(), np.zeros((3, 77)),\
                          ADM_QED_lq_lq(Qu), np.zeros((3, 31)) )),\
              np.hstack(( np.zeros((3, 4)), ADM_QED_lq_q(),\
                          np.zeros((3, 76)), ADM_QED_lq_lq(Qd), np.zeros((3, 28)) )),\
              np.hstack(( np.zeros((3, 8)), ADM_QED_lq_q(),\
                          np.zeros((3, 75)), ADM_QED_lq_lq(Qd), np.zeros((3, 25)) )),\
              np.hstack(( np.zeros((3, 12)), ADM_QED_lq_q(),\
                          np.zeros((3, 74)), ADM_QED_lq_lq(Qu), np.zeros((3, 22)) )),\
              np.hstack(( np.zeros((3, 16)), ADM_QED_lq_q(),\
                          np.zeros((3, 73)), ADM_QED_lq_lq(Qd), np.zeros((3, 19)) )),\
              np.hstack(( ADM_QED_lq_q(), np.zeros((3, 92)),\
                          ADM_QED_lq_lq(Qu), np.zeros((3, 16)) )),\
              np.hstack(( np.zeros((3, 4)), ADM_QED_lq_q(),\
                          np.zeros((3, 91)), ADM_QED_lq_lq(Qd), np.zeros((3, 13)) )),\
              np.hstack(( np.zeros((3, 8)), ADM_QED_lq_q(),\
                          np.zeros((3, 90)), ADM_QED_lq_lq(Qd), np.zeros((3, 10)) )),\
              np.hstack(( ADM_QED_lq_q(), np.zeros((3, 101)),\
                          ADM_QED_lq_lq(Qu), np.zeros((3, 7)) )),\
              np.hstack(( np.zeros((3, 4)), ADM_QED_lq_q(),\
                          np.zeros((3, 100)), ADM_QED_lq_lq(Qd), np.zeros((3, 4)) )),\
              np.hstack(( np.zeros((3, 8)), ADM_QED_lq_q(),\
                          np.zeros((3, 99)), ADM_QED_lq_lq(Qd), np.zeros((3, 1)) )),\
              np.hstack(( np.zeros((1, 81)), ADM_QED_Q_eq(), ADM_QED_Q_eq(), ADM_QED_Q_eq(),\
                          ADM_QED_Q_eq(), ADM_QED_Q_eq(), np.zeros((1, 19)) )) ))


#-----------#
# 4-flavor: #
#-----------#

def ADM_QED_4(Qu,Qd):
    return np.vstack((\
              np.hstack(( ADM_QED_q_q(), np.zeros((4, 80)) )),\
              np.hstack(( np.zeros((4, 4)),  ADM_QED_q_q(), np.zeros((4, 76)) )),\
              np.hstack(( np.zeros((4, 8)),  ADM_QED_q_q(), np.zeros((4, 72)) )),\
              np.hstack(( np.zeros((4, 12)), ADM_QED_q_q(), np.zeros((4, 68)) )),\
              np.hstack(( ADM_QED_w_q(), ADM_QED_w_q(), ADM_QED_w_q(), ADM_QED_w_q(),\
                          ADM_QED_w_w(), np.zeros((1, 67)) )),\
              np.hstack(( ADM_QED_qqp_q(),\
                          ADM_QED_qqp_qp(),\
                          np.zeros((6, 9)), ADM_QED_qqp_qqp(Qu, Qd), np.zeros((6, 61)) )),\
              np.hstack(( ADM_QED_qqp_q(),\
                          np.zeros((6, 4)),\
                          ADM_QED_qqp_qp(),\
                          np.zeros((6, 11)), ADM_QED_qqp_qqp(Qu, Qd), np.zeros((6, 55)) )),\
              np.hstack(( np.zeros((6, 4)),\
                          ADM_QED_qqp_q(),\
                          ADM_QED_qqp_qp(),\
                          np.zeros((6, 17)), ADM_QED_qqp_qqp(Qd, Qd), np.zeros((6, 49)) )),\
              np.hstack(( ADM_QED_qqp_q(),\
                          np.zeros((6, 8)),\
                          ADM_QED_qqp_qp(),\
                          np.zeros((6,19)), ADM_QED_qqp_qqp(Qu, Qu), np.zeros((6, 43)) )),\
              np.hstack(( np.zeros((6, 4)),\
                          ADM_QED_qqp_q(),\
                          np.zeros((6, 4)),\
                          ADM_QED_qqp_qp(),\
                          np.zeros((6, 25)), ADM_QED_qqp_qqp(Qd, Qu), np.zeros((6, 37)) )),\
              np.hstack(( np.zeros((6, 8)),\
                          ADM_QED_qqp_q(),\
                          ADM_QED_qqp_qp(),\
                          np.zeros((6, 31)), ADM_QED_qqp_qqp(Qd, Qu), np.zeros((6, 31)) )),\
              np.hstack(( ADM_QED_lq_q(), np.zeros((3, 49)),\
                          ADM_QED_lq_lq(Qu), np.zeros((3, 28)) )),\
              np.hstack(( np.zeros((3, 4)), ADM_QED_lq_q(),\
                          np.zeros((3, 48)), ADM_QED_lq_lq(Qd), np.zeros((3, 25)) )),\
              np.hstack(( np.zeros((3, 8)), ADM_QED_lq_q(),\
                          np.zeros((3, 47)), ADM_QED_lq_lq(Qd), np.zeros((3, 22)) )),\
              np.hstack(( np.zeros((3, 12)), ADM_QED_lq_q(),\
                          np.zeros((3, 46)), ADM_QED_lq_lq(Qu), np.zeros((3, 19)) )),\
              np.hstack(( ADM_QED_lq_q(), np.zeros((3, 61)),\
                          ADM_QED_lq_lq(Qu), np.zeros((3, 16)) )),\
              np.hstack(( np.zeros((3, 4)), ADM_QED_lq_q(),\
                          np.zeros((3, 60)), ADM_QED_lq_lq(Qd), np.zeros((3, 13)) )),\
              np.hstack(( np.zeros((3, 8)), ADM_QED_lq_q(),\
                          np.zeros((3, 59)), ADM_QED_lq_lq(Qd), np.zeros((3, 10)) )),\
              np.hstack(( ADM_QED_lq_q(), np.zeros((3, 70)),\
                          ADM_QED_lq_lq(Qu), np.zeros((3, 7)) )),\
              np.hstack(( np.zeros((3, 4)), ADM_QED_lq_q(),\
                          np.zeros((3, 69)), ADM_QED_lq_lq(Qd), np.zeros((3, 4)) )),\
              np.hstack(( np.zeros((3, 8)), ADM_QED_lq_q(),\
                          np.zeros((3, 68)), ADM_QED_lq_lq(Qd), np.zeros((3, 1)) )),\
              np.hstack(( np.zeros((1, 53)), ADM_QED_Q_eq(), ADM_QED_Q_eq(), ADM_QED_Q_eq(),\
                          ADM_QED_Q_eq(), np.zeros((1, 19)) )) ))


#-----------#
# 3-flavor: #
#-----------#

def ADM_QED_3(Qu,Qd):
    return np.vstack((\
              np.hstack(( ADM_QED_q_q(), np.zeros((4, 55)) )),\
              np.hstack(( np.zeros((4, 4)),  ADM_QED_q_q(), np.zeros((4, 51)) )),\
              np.hstack(( np.zeros((4, 8)),  ADM_QED_q_q(), np.zeros((4, 47)) )),\
              np.hstack(( ADM_QED_w_q(), ADM_QED_w_q(), ADM_QED_w_q(),\
                          ADM_QED_w_w(), np.zeros((1, 46)) )),\
              np.hstack(( ADM_QED_qqp_q(),\
                          ADM_QED_qqp_qp(),\
                          np.zeros((6, 5)), ADM_QED_qqp_qqp(Qu, Qd), np.zeros((6, 40)) )),\
              np.hstack(( ADM_QED_qqp_q(),\
                          np.zeros((6, 4)),\
                          ADM_QED_qqp_qp(),\
                          np.zeros((6, 7)), ADM_QED_qqp_qqp(Qu, Qd), np.zeros((6, 34)) )),\
              np.hstack(( np.zeros((6, 4)),\
                          ADM_QED_qqp_q(),\
                          ADM_QED_qqp_qp(),\
                          np.zeros((6, 13)), ADM_QED_qqp_qqp(Qd, Qd), np.zeros((6, 28)) )),\
              np.hstack(( ADM_QED_lq_q(), np.zeros((3, 27)),\
                          ADM_QED_lq_lq(Qu), np.zeros((3, 25)) )),\
              np.hstack(( np.zeros((3, 4)), ADM_QED_lq_q(),\
                          np.zeros((3, 26)), ADM_QED_lq_lq(Qd), np.zeros((3, 22)) )),\
              np.hstack(( np.zeros((3, 8)), ADM_QED_lq_q(),\
                          np.zeros((3, 25)), ADM_QED_lq_lq(Qd), np.zeros((3, 19)) )),\
              np.hstack(( ADM_QED_lq_q(), np.zeros((3, 36)),\
                          ADM_QED_lq_lq(Qu), np.zeros((3, 16)) )),\
              np.hstack(( np.zeros((3, 4)), ADM_QED_lq_q(),\
                          np.zeros((3, 35)), ADM_QED_lq_lq(Qd), np.zeros((3, 13)) )),\
              np.hstack(( np.zeros((3, 8)), ADM_QED_lq_q(),\
                          np.zeros((3, 34)), ADM_QED_lq_lq(Qd), np.zeros((3, 10)) )),\
              np.hstack(( ADM_QED_lq_q(), np.zeros((3, 45)),\
                          ADM_QED_lq_lq(Qu), np.zeros((3, 7)) )),\
              np.hstack(( np.zeros((3, 4)), ADM_QED_lq_q(),\
                          np.zeros((3, 44)), ADM_QED_lq_lq(Qd), np.zeros((3, 4)) )),\
              np.hstack(( np.zeros((3, 8)), ADM_QED_lq_q(),\
                          np.zeros((3, 43)), ADM_QED_lq_lq(Qd), np.zeros((3, 1)) )),\
              np.hstack(( np.zeros((1, 31)), ADM_QED_Q_eq(), ADM_QED_Q_eq(), ADM_QED_Q_eq(),\
                          np.zeros((1, 19)) )) ))



def full_ADM_5(mu,md,ms,mc,mb,me,mmu,mtau,vev):
    return np.array([ADM_5(mu,md,ms,mc,mb,me,mmu,mtau,vev,2/3,-1/3,-1),\
                     ADM_QED_5(2/3,-1/3)])

def full_ADM_4(mu,md,ms,mc,me,mmu,mtau,vev):
    return np.array([ADM_4(mu,md,ms,mc,me,mmu,mtau,vev,2/3,-1/3,-1),\
                     ADM_QED_4(2/3,-1/3)])

def full_ADM_3(mu,md,ms,me,mmu,mtau,vev):
    return np.array([ADM_3(mu,md,ms,me,mmu,mtau,vev,2/3,-1/3,-1),\
                     ADM_QED_3(2/3,-1/3)])
