# Dataset Information

## NSL-KDD Dataset

This project uses a simulated version of the NSL-KDD dataset.

### Features (41 total):
- **Basic features**: duration, protocol_type, service, flag, src_bytes, dst_bytes, land, wrong_fragment, urgent
- **Content features**: hot, num_failed_logins, logged_in, num_compromised, root_shell, su_attempted, num_root, num_file_creations, num_shells, num_access_files, num_outbound_cmds, is_host_login, is_guest_login
- **Traffic features**: count, srv_count, serror_rate, srv_serror_rate, rerror_rate, srv_rerror_rate, same_srv_rate, diff_srv_rate, srv_diff_host_rate
- **Host-based features**: dst_host_count, dst_host_srv_count, dst_host_same_srv_rate, dst_host_diff_srv_rate, dst_host_same_src_port_rate, dst_host_srv_diff_host_rate, dst_host_serror_rate, dst_host_srv_serror_rate, dst_host_rerror_rate, dst_host_srv_rerror_rate

### Attack Categories:
- **Normal**: Legitimate traffic
- **DoS**: Denial of Service attacks (neptune, smurf, pod, teardrop, land, back, apache2...)
- **Probe**: Surveillance/scanning attacks (portsweep, ipsweep, nmap, satan...)
- **R2L**: Remote to Local attacks (ftp_write, imap, phf, multihop, warezmaster...)
- **U2R**: User to Root attacks (buffer_overflow, rootkit, loadmodule, perl...)

## Real Dataset Download
For production use, download from:
https://www.unb.ca/cic/datasets/nsl.html
