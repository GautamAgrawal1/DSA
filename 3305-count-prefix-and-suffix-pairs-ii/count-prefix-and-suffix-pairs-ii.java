class Solution {
    static class Node{
        Map<Integer,Node>map;
        int count;
        Node(){
            map=new HashMap<>();
            count=0;
        }
    }
    public long countPrefixSuffixPairs(String[] words) {
        long ans=0;
        Node root=new Node();
        for(String word:words){
            int n=word.length();
            Node current=root;
            for(int i=0;i<n;i++){
                int one=word.charAt(i);
                int last=word.charAt(n-1-i);
                int key=one*26+last;

                if(!current.map.containsKey(key)){
                    current.map.put(key,new Node());
                }
                current=current.map.get(key);
                ans+=current.count;
            }
            current.count++;
        }
        return ans;
    }
}