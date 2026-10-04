/**
 * Definition for a binary tree node.
 * public class TreeNode {
 *     int val;
 *     TreeNode left;
 *     TreeNode right;
 *     TreeNode() {}
 *     TreeNode(int val) { this.val = val; }
 *     TreeNode(int val, TreeNode left, TreeNode right) {
 *         this.val = val;
 *         this.left = left;
 *         this.right = right;
 *     }
 * }
 */
class Solution {
    public int minimumOperations(TreeNode root) {
        if(root==null){
            return 0;
        }
        Queue<TreeNode> q=new LinkedList<>();
        int ans=0;
        ArrayList<Integer>an=new ArrayList<>();
        q.add(root);
        q.add(null);
        while(!q.isEmpty()){
            TreeNode curr=q.remove();
            if(curr==null){
                ans+=minopr(an);
                an.clear();
                if(q.isEmpty()){
                    break;
                }
                else{
                    q.add(null);
                }
            }
            else{
                an.add(curr.val);
                if(curr.left!=null){
                    q.add(curr.left);
                }
                if(curr.right!=null){
                    q.add(curr.right);
                }
            }
        }
        return ans;
    }
    public int minopr(ArrayList<Integer>arr){
        int n=arr.size();
        boolean[]vis=new boolean[n];
        HashMap<Integer, Integer>map= new HashMap<>();
        for(int i=0;i<n;i++) 
            map.put(arr.get(i),i);

        Collections.sort(arr);
        int swaps=0;
        for(int i=0;i<n;i++) {
            if(vis[i] || map.get(arr.get(i))==i){
                continue;
            }
            int j=i;
            int cycleSize=0;
            while(!vis[j]){
                vis[j]=true;
                j=map.get(arr.get(j));
                cycleSize++;
            }
            if(cycleSize>0){
                swaps+=(cycleSize - 1);
            }
        }
        return swaps;
    }
} 