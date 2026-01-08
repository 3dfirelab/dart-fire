#/bin/bash
HOST=hostname
make clean
f2py -m interp -h interp.pyf src/*.f90 --overwrite-signature

if [ "$HOSTNAME" = "andall" ]; then
    f2py -c --fcompiler=gnu95 interp.pyf src/*.f90  --f90flags='-fdefault-real-8 -fdefault-double-8 -fcray-pointer -O0 -finit-real=snan -g -fbounds-check -Wall -fbacktrace'
fi

if [ "$HOSTNAME" = "ubu" ]; then
    f2py -c --fcompiler=gnu95 interp.pyf src/*.f90  --f90flags='-fdefault-real-8 -fdefault-double-8 -fcray-pointer -O0 -finit-real=snan -g -fbounds-check -Wall -fbacktrace'
fi

if [ "$HOSTNAME" = "wandle" ]; then
    f2py -c --fcompiler=gnu95 interp.pyf src/*.f90  --f90flags='-fdefault-real-8 -fdefault-double-8 -fcray-pointer -O0 -finit-real=snan -g -fbounds-check -Wall -fbacktrace'
fi

if [ "$HOSTNAME" = "pyro" ]; then
    f2py -c --fcompiler=gnu95 interp.pyf src/*.f90  --f90flags='-fdefault-real-8 -fdefault-double-8 -fcray-pointer -O0 -g -fbounds-check -Wall -fbacktrace'
fi

if [ "$HOSTNAME" = "moritz" ]; then
    f2py -c --fcompiler=gnu95 interp.pyf src/*.f90  --f90flags='-fdefault-real-8 -fdefault-double-8 -fcray-pointer -O0 -finit-real=snan -g -fbounds-check -Wall -fbacktrace'
fi

if [[ $HOSTNAME == *"kraken"* ]] ; then
    f2py -c --fcompiler=gnu95 interp.pyf src/*.f90  --f90flags='-fdefault-real-8 -fdefault-double-8 -fcray-pointer -O0 -finit-real=snan -g -fbounds-check -Wall -fbacktrace'
fi

if [ "$HOSTNAME" = "coreff" ]; then
    #export path_bin=/home/paugam/DART581_1213/mypy/python/bin
	#export LD_LIBRARY_PATH=/home/paugam/DART581_1213/mypy/python/ld_preload:$LD_LIBRARY_PATH
	#$path_bin/f2py -c --fcompiler=gnu95 interp.pyf src/*.f90  --f90flags='-fdefault-real-8 -fdefault-double-8 -fcray-pointer -O0 -finit-real=snan -g -fbounds-check -Wall -fbacktrace'
	f2py -c --fcompiler=gnu95 interp.pyf src/*.f90  --f90flags='-fdefault-real-8 -fdefault-double-8 -fcray-pointer -O0 -finit-real=snan -g -fbounds-check -Wall -fbacktrace'
fi

