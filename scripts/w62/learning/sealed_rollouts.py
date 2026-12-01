"""Name sealed physical-original transport groups independently of scientific curve checkpoints."""


def archive_label(head,receipt,scientific_nodes,early):
    v=receipt["version"]+1
    if receipt["status"]!="updated" or receipt["cumulative_used"] in scientific_nodes:
        return f"{head}-v{v:03d}-{receipt['status']}"
    if early and receipt["cumulative_used"]>0 and receipt["cumulative_used"]%1024==0:
        return f"{head}-v{v:03d}-closed-rollouts"
    return None

