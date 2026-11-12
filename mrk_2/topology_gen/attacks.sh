#/!/bash/ 

#TCP SYN Port Scan
nmap -sS <target>

#Stealth Xmas Scan
nmap -sX <target>

#Stealth NULL Scan
nmap -sN <target>

#TCP SYN FLOOD DoS
hping3 -S --flood

#ICMP Ping Flood
ping -t -l 65500

#DNS Tunneling & Exfiltration 
iodine, dnscat2

#High-Entropy DNS Query
Malware C2 Beacons 

#ARP Cache Poisoning
arpspoof, bettercap   

#Volumetric Traffic Anomaly
Botnet Floods / Spikes
