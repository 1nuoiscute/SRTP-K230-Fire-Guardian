# POSIX awk, one persistent process. Producer ms and Linux uptime have different origins.
function min(a,b){return a<b?a:b}
function max(a,b){return a>b?a:b}
function readfile(path,    s){
    if ((getline s < path)<=0) s=""
    close(path)
    return s
}
function reset_window(){
    first=1; last=hits=confirmed=warning=0
    for(i in hit) delete hit[i]
    for(i in stamp) delete stamp[i]
    for(i in recent) delete recent[i]
    clear_start=streak=-1
}
function parse_frame(line,   n,j,x,y,r,b,s,area,inside,previous){
    n=split(line,v)
    if(length(line)>2048 || n<9 || v[1]!="SRTP_VIS2" || length(v[9])!=16 || v[9]~/[^a-f0-9]/) return 0
    for(j=2;j<=n;j++) if(j!=9 && v[j]!~/^[0-9]+$/) return 0
    if(v[2]+0<=0 || v[3]+0<=0 || v[5]<1 || v[6]<1 || v[5]>4096 || v[6]>4096 ||
       v[7]>100 || n!=9+5*min(v[7],12) || v[8]+0!=(n==9?0:v[14]+0)) return 0
    outside=0
    previous=1000000
    for(j=10;j<=n;j+=5){
        x=v[j]/1e6; y=v[j+1]/1e6; r=v[j+2]/1e6; b=v[j+3]/1e6; s=v[j+4]+0
        if(x>=r || y>=b || r>1 || b>1 || s<250000 || s>previous) return 0
        previous=s
        area=(r-x)*(b-y)
        inside=max(0,min(r,roi[3])-max(x,roi[1]))*max(0,min(b,roi[4])-max(y,roi[2]))
        if(s>=score && 1-inside/area>=edge) outside=1
    }
    return 1
}
function vision(    id,t,j,count){
    if(!enabled) return
    if(now-seen>gap) reset_window()
    if(!parse_frame(readfile(vispath))){
        if(started && now-seen>ttl) visfault="VIS_STALE"
        else if(started || v[1]!="") visfault="VIS_INVALID"
        reset_window()
        return
    }
    id=v[2] ":" v[9] ":" v[5] ":" v[6]
    t=v[4]+0
    if(id!=session) reset_window()
    else if(v[3]+0<=seq || t<=ts){
        if(now-seen>ttl) visfault="VIS_STALE"
        return
    } else if(t-ts>gap) reset_window()
    started=1; seen=now; session=id; seq=v[3]+0; ts=t; visfault=""
    # Recovery requires fresh, consecutive in-ROI/empty frames, even after a freeze.
    if(outside || v[7]>12) clear_start=-1
    else if(clear_start<0) clear_start=t
    else if(t-clear_start>=window) visual_hold=0
    recent[last%5]=outside
    count=0
    for(j in recent) count+=recent[j]
    confirmed=outside && count>=3
    if(!confirmed) streak=-1
    else if(streak<0) streak=now
    stamp[++last]=t
    hit[last]=confirmed
    hits+=confirmed
    while(stamp[first]<t-window){
        hits-=hit[first]
        delete hit[first]
        delete stamp[first++]
    }
    warning=confirmed && last-first+1>=samples && hits>=ratio*(last-first+1)
}
function sensors(    n,base){
    n=split(readfile(sensorpath),a)
    valid=n==10 && a[1]=="v2" && a[2]~/^[0-9]+$/ && a[2]>0
    gas=valid && a[9]~/^[0-9]+$/ ? a[9]+0 : -1
    flame=valid && a[10]~/^[0-9]+$/ ? a[10]+0 : -1
    temp=valid && a[3]==1 && a[4]~/^[0-9]+([.][0-9]+)?$/ ? a[4]+0 : -1
    if(valid && a[2]!=bridge){
        if(now-updated>freeze || a[2]+0<bridge) clear_history()
        bridge=a[2]+0; updated=now
        if(temp>=0){
            times[++tailidx]=now; temps[tailidx]=temp
            base=now-rise_ms
            while(headidx<tailidx && times[headidx+1]<=base){
                delete times[headidx]; delete temps[headidx++]
            }
            rise=times[headidx]<=base ? temp-temps[headidx] : 0
        }
    }
    frozen=valid && now-updated>freeze
    if(temp<0 || frozen) clear_history()
    missing=(gas<0)+(flame<0)+(temp<0)
    fault=frozen?"BRIDGE_FREEZE":(missing?"FAULT":"")
    hard=gas>=ga?"gas":(flame>=fa?"flame":(temp>=ta?"heat":(rise>=ra?"rise":"")))
    if(!hard || frozen) alarm_since=-1
    else if(alarm_since<0) alarm_since=now
}
function clear_history(    j){
    for(j in times) delete times[j]
    for(j in temps) delete temps[j]
    headidx=1; tailidx=rise=0
}
function tick(    level,reason,want,key,event,path,high,name){
    sensors()
    vision()
    high=confirmed && alarm_since>=0 && min(seen,updated)-max(streak,alarm_since)>=3000
    level=high?"HIGH":(warning?"WARNING":(confirmed?"WATCH":"NORMAL"))
    reason=hard?hard:(fault?fault:(visfault?visfault:level))
    if(warning || high) visual_hold=1
    if(visual_hold && reason=="NORMAL") reason="visual-hold"
    want=prev
    if(hard || frozen || visual_hold) want="closed"
    else if(missing==3) want=policy=="open"?"open":"closed"
    else if(!missing && gas<=gc && flame<=fc && temp<tc && rise<=rc && !confirmed && !visfault) want="open"
    else if(!prev) want="closed"
    if(want!=prev){
        if(system("sh \"$VALVE\" " (want=="open"?"open":"close") " >/dev/null 2>&1")!=0){
            system("sh \"$VALVE\" close >/dev/null 2>&1")
            fault="VALVE_ERROR"; reason=fault; want="closed"; prev=""
        } else prev=want
    }
    key=level fault visfault want reason ":" (gas<0) ":" (flame<0) ":" (temp<0)
    if(key!=old){
        old=key
        event=sprintf("{\"ms\":%.0f,\"level\":\"%s\",\"fault\":\"%s\",\"vision\":\"%s\",\"valve\":\"%s\",\"reason\":\"%s\",\"gas_mv\":%g,\"flame_mv\":%g,\"temp_c\":%g,\"rise_c\":%g}",now,level,fault,visfault,want,reason,gas,flame,temp,rise)
        print event >> logpath
        close(logpath)
        name=sprintf("%015.0f-%s-%06d.json",now,ENVIRON["GUARD_PID"],++serial)
        path=queue "/" name
        print event > (path ".tmp")
        close(path ".tmp")
        system("cd \"$EVENT_QUEUE\" && mv " name ".tmp " name)
    }
    print want,gas,flame,temp,reason,level,(fault?fault:"-"),(visfault?visfault:"-"),hits,last-first+1,rise > state
    close(state)
    if(replay){print event_level(level,want); fflush()}
}
function event_level(level,want){return level " " want " " (fault?fault:"-") " " (visfault?visfault:"-")}
BEGIN {
    sensorpath=ENVIRON["STATUS"]; vispath=ENVIRON["VIS_FILE"]
    queue=ENVIRON["EVENT_QUEUE"]; logpath=ENVIRON["LOG"]; state=ENVIRON["STATE"]
    enabled=ENVIRON["VIS_ENABLE"]+0
    if(enabled && (score<250000 || score>1000000 || edge<=0 || edge>1 || ratio<=0 ||
        ratio>1 || samples<2 || gap<=0 || ttl<gap || window<gap ||
        ENVIRON["VIS_ROI"]~/[^0-9.,]/ || split(ENVIRON["VIS_ROI"],roi,",")!=4 || roi[1]<0 || roi[2]<0 ||
        roi[3]>1 || roi[4]>1 || roi[1]+0>=roi[3]+0 || roi[2]+0>=roi[4]+0)){
        enabled=0; visfault="VIS_CONFIG"
    }
    for(k in roi) if(roi[k]!~/^[0-9]+([.][0-9]+)?$/){
        enabled=0; visfault="VIS_CONFIG"
    }
    reset_window(); clear_history(); alarm_since=-1
    while(1){
        if(replay){
            if((getline)<=0) break
            now=$1+0
            sensorpath=$2; vispath=$3
        } else {
            split(readfile("/proc/uptime"),clockparts)
            now=int(clockparts[1]*1000+0.5)
        }
        tick()
        if(!replay && system("sleep " poll)!=0) exit 1
    }
}
